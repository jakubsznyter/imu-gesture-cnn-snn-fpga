----------------------------------------------------------------------------------
-- CTRL : SPI master for the LSM6DSO32 IMU (PYNQ-Z2)
--
-- SPI mode 3 (SCLK idles high, MOSI changes on the falling edge, the sensor
-- samples on the rising edge). One transfer = 16 bits:
--      bit 15     : R/W (1 = read)
--      bits 14..8 : register address
--      bits  7..0 : data (write) or the sensor's answer (read)
-- SCLK period = 2 * HALF_PERIOD clock cycles (100 MHz / 50 = 2 MHz).
--
-- After reset the sensor is configured automatically:
--      CTRL1_XL (0x10) <= 0x40 : accelerometer 104 Hz, +/-4 g (LSM6DSO32)
--      CTRL2_G  (0x11) <= 0x40 : gyroscope     104 Hz, +/-250 dps
-- then CTRL waits SETTLE_CYCLES (1.25 ms) before it accepts read requests.
-- A read is started by en = '1' (synchronised with two flip-flops); when the
-- byte is ready, data1 holds it and data_ready pulses for one clock.
----------------------------------------------------------------------------------
library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;

entity CTRL is
    generic (
        HALF_PERIOD : integer := 25                       -- clocks per SCLK half period
    );
    port (
        clk        : in  std_logic;
        rst        : in  std_logic;                       -- asynchronous, active high
        en         : in  std_logic;                       -- request: read register addr1
        addr1      : in  std_logic_vector(7 downto 0);    -- register address (bit 7 unused)
        data1      : out std_logic_vector(7 downto 0);    -- byte read from the sensor
        data_ready : out std_logic;                       -- 1-clock pulse: data1 is new
        cs         : out std_logic;
        SCLK       : out std_logic;
        MOSI       : out std_logic;
        MISO       : in  std_logic
    );
end CTRL;

architecture rtl of CTRL is

    type state_t is (idle, start_transfer, drive_bit, sample_bit, finish_transfer, publish, settle);
    signal state : state_t := idle;

    -- power-up configuration: two register writes, then normal operation
    type config_t is (write_ctrl1_xl, write_ctrl2_g, done);
    signal config_step : config_t := write_ctrl1_xl;

    constant CMD_CTRL1_XL  : std_logic_vector(15 downto 0) := x"1052"; -- write 0x52 to 0x10: XL 208 Hz, +/-4 g, LPF2 on (ODR/4 = 52 Hz)
    constant CMD_CTRL2_G   : std_logic_vector(15 downto 0) := x"1150"; -- write 0x50 to 0x11: G 208 Hz, +/-250 dps
    constant SETTLE_CYCLES : integer := 125000;                       -- 1.25 ms at 100 MHz

    signal command      : std_logic_vector(15 downto 0) := (others => '0'); -- bits sent on MOSI
    signal is_read      : std_logic := '0';
    signal bit_index    : integer range 0 to 15 := 15;
    signal div_count    : integer range 0 to HALF_PERIOD - 1 := 0;
    signal settle_count : integer range 0 to SETTLE_CYCLES := 0;
    signal received     : std_logic_vector(7 downto 0) := (others => '0');  -- shift register
    signal result       : std_logic_vector(7 downto 0) := (others => '0');  -- last byte read

    signal en_meta, en_sync : std_logic := '0';                             -- synchroniser

    signal cs_i, sclk_i, mosi_i, data_ready_i : std_logic;

begin

    cs         <= cs_i;
    SCLK       <= sclk_i;
    MOSI       <= mosi_i;
    data1      <= result;
    data_ready <= data_ready_i;

    process(clk, rst)
    begin
        if rst = '1' then
            state        <= idle;
            config_step  <= write_ctrl1_xl;
            command      <= (others => '0');
            is_read      <= '0';
            bit_index    <= 15;
            div_count    <= 0;
            settle_count <= 0;
            received     <= (others => '0');
            result       <= (others => '0');
            en_meta      <= '0';
            en_sync      <= '0';
            cs_i         <= '1';
            sclk_i       <= '1';
            mosi_i       <= '0';
            data_ready_i <= '0';

        elsif rising_edge(clk) then
            -- two flip-flops against metastability on the request line
            en_meta <= en;
            en_sync <= en_meta;

            data_ready_i <= '0';                      -- default: no new byte

            case state is

                -- choose what to send next
                when idle =>
                    case config_step is
                        when write_ctrl1_xl =>
                            command <= CMD_CTRL1_XL;
                            is_read <= '0';
                            state   <= start_transfer;
                        when write_ctrl2_g =>
                            command <= CMD_CTRL2_G;
                            is_read <= '0';
                            state   <= start_transfer;
                        when done =>
                            if en_sync = '1' then
                                command <= '1' & addr1(6 downto 0) & x"00";  -- read request
                                is_read <= '1';
                                state   <= start_transfer;
                            end if;
                    end case;

                -- select the sensor
                when start_transfer =>
                    cs_i      <= '0';
                    bit_index <= 15;
                    div_count <= 0;
                    received  <= (others => '0');
                    state     <= drive_bit;

                -- first half of an SCLK period: SCLK low, put the bit on MOSI
                when drive_bit =>
                    if div_count = 0 then
                        sclk_i <= '0';
                        mosi_i <= command(bit_index);
                    end if;
                    if div_count = HALF_PERIOD - 1 then
                        div_count <= 0;
                        state     <= sample_bit;
                    else
                        div_count <= div_count + 1;
                    end if;

                -- second half: SCLK high (sensor samples MOSI), we read MISO
                when sample_bit =>
                    if div_count = 0 then
                        sclk_i <= '1';
                    end if;
                    if div_count = HALF_PERIOD - 1 then
                        div_count <= 0;
                        if bit_index < 8 then                -- data phase: shift in MISO
                            received <= received(6 downto 0) & MISO;
                        end if;
                        if bit_index = 0 then
                            state <= finish_transfer;
                        else
                            bit_index <= bit_index - 1;
                            state     <= drive_bit;
                        end if;
                    else
                        div_count <= div_count + 1;
                    end if;

                -- deselect the sensor and decide what comes next
                when finish_transfer =>
                    cs_i <= '1';
                    if is_read = '1' then
                        result <= received;
                        state  <= publish;
                    else
                        case config_step is
                            when write_ctrl1_xl =>
                                config_step <= write_ctrl2_g;
                                state       <= idle;
                            when others =>
                                config_step <= done;
                                state       <= settle;
                        end case;
                    end if;

                -- tell the controller that data1 holds a new byte
                when publish =>
                    data_ready_i <= '1';
                    state        <= idle;

                -- give the sensor time after the configuration
                when settle =>
                    if settle_count = SETTLE_CYCLES then
                        settle_count <= 0;
                        state        <= idle;
                    else
                        settle_count <= settle_count + 1;
                    end if;

            end case;
        end if;
    end process;

end rtl;
