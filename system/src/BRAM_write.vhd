----------------------------------------------------------------------------------
-- BRAM_write : IMU acquisition controller (PYNQ-Z2)
--
-- Mailbox in the shared BRAM (byte offsets, CPU base 0x40000000):
--   0x00 REQUEST  (CPU writes /= 0 to start a measurement)
--   0x08 STATUS   (FPGA writes 0x80000000 when all data are stored)
--   0x0C WHO_AM_I (FPGA, expected 0x6C)
--   0x10..0x18 accel X,Y,Z  /  0x1C..0x24 gyro X,Y,Z  (signed 16 bit,
--              sign-extended to 32 bit)
--
-- One measurement = 14 SPI reads, addresses come from the Address_handler
-- (Addr_Counter + Addr_ctrl ROM): WHO_AM_I, STATUS_REG, 6 x (low, high) byte.
-- The first byte (index 0) is WHO_AM_I. After that, an even sensor address is
-- a low byte (kept), an odd one a high byte (axis complete -> written).
-- While REQUEST stays /= 0 the controller measures again and again, so the
-- CPU clears REQUEST after it sees STATUS bit 31.
----------------------------------------------------------------------------------
library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;

entity BRAM_write is
    Port (
        clk        : in  STD_LOGIC;
        rst        : in  STD_LOGIC;                      -- synchronous, active high
        -- from the SPI master (CTRL)
        data_in    : in  STD_LOGIC_VECTOR(7 downto 0);   -- byte read from the sensor
        data_ready : in  STD_LOGIC;                      -- 1-clock pulse: data_in valid
        -- from/to the Address_handler
        addres     : in  STD_LOGIC_VECTOR(7 downto 0);   -- sensor register being read
        spi_en     : out STD_LOGIC;                      -- 1-clock pulse: start SPI read
        next_reg   : out STD_LOGIC;                      -- 1-clock pulse: go to next register
        addr_reset : out STD_LOGIC;                      -- 1-clock pulse: back to first register
        -- BRAM port B
        bram_dout  : in  STD_LOGIC_VECTOR(31 downto 0);
        bram_addr  : out STD_LOGIC_VECTOR(31 downto 0);  -- byte address
        bram_din   : out STD_LOGIC_VECTOR(31 downto 0);
        bram_en    : out STD_LOGIC;
        bram_we    : out STD_LOGIC_VECTOR(3 downto 0)
    );
end BRAM_write;

architecture Behavioral of BRAM_write is

    type state_t is (idle, reset_addr, start_spi, wait_byte, write_bram, next_register, finish);
    signal state : state_t := idle;

    constant LAST_INDEX  : natural := 13;                     -- 14 registers: index 0..13
    constant ADDR_STATUS : unsigned(31 downto 0) := x"00000008";
    constant ADDR_WHOAMI : unsigned(31 downto 0) := x"0000000C";
    constant STATUS_DONE : std_logic_vector(31 downto 0) := x"80000000";

    signal reg_index : unsigned(3 downto 0)          := (others => '0');  -- which register of the list
    signal low_byte  : std_logic_vector(7 downto 0)  := (others => '0');  -- low byte of current axis
    signal axis_word : std_logic_vector(31 downto 0) := (others => '0');  -- word to be written
    signal dest_addr : unsigned(31 downto 0)         := (others => '0');  -- where to write it

    -- BRAM byte address for an axis, chosen from the sensor register address
    -- of its high byte:
    --   accelerometer 0x29, 0x2B, 0x2D -> slots 0, 1, 2 -> 0x10, 0x14, 0x18
    --   gyroscope     0x23, 0x25, 0x27 -> slots 3, 4, 5 -> 0x1C, 0x20, 0x24
    -- (integer division "/" rounds toward zero, as in the original design)
    function axis_bram_addr(a : std_logic_vector(7 downto 0)) return unsigned is
        variable reg  : integer := to_integer(unsigned(a));
        variable slot : integer;
    begin
        if reg >= 16#28# and reg <= 16#2D# then
            slot := (reg - 16#28#) / 2;            -- accelerometer
        else
            slot := (reg - 16#22#) / 2 + 3;        -- gyroscope
        end if;
        return unsigned(to_signed(16#10# + 4 * slot, 32));
    end function;

begin

    ------------------------------------------------------------------------
    -- Control: state machine and register index (with synchronous reset)
    ------------------------------------------------------------------------
    control : process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state     <= idle;
                reg_index <= (others => '0');
            else
                case state is

                    -- wait for the CPU: REQUEST word (address 0x00) /= 0
                    when idle =>
                        if bram_dout /= x"00000000" then
                            state <= reset_addr;
                        end if;

                    -- restart the register list
                    when reset_addr =>
                        reg_index <= (others => '0');
                        state     <= start_spi;

                    -- ask the SPI master for the current register
                    when start_spi =>
                        state <= wait_byte;

                    -- wait for the byte from the sensor
                    when wait_byte =>
                        if data_ready = '1' then
                            if reg_index = 0 or addres(0) = '1' then
                                state <= write_bram;     -- WHO_AM_I or high byte: store a word
                            else
                                state <= next_register;  -- STATUS_REG or low byte: keep going
                            end if;
                        end if;

                    when write_bram =>
                        if reg_index >= LAST_INDEX then
                            state <= finish;
                        else
                            state <= next_register;
                        end if;

                    when next_register =>
                        reg_index <= reg_index + 1;
                        state     <= start_spi;

                    -- all axes stored: tell the CPU
                    when finish =>
                        state <= idle;

                end case;
            end if;
        end if;
    end process;

    ------------------------------------------------------------------------
    -- Data: build the word to write and its address (no reset needed)
    ------------------------------------------------------------------------
    data_path : process(clk)
    begin
        if rising_edge(clk) then
            if rst = '0' and state = wait_byte and data_ready = '1' then
                if reg_index = 0 then
                    -- WHO_AM_I: store the byte as it is
                    axis_word <= x"000000" & data_in;
                    dest_addr <= ADDR_WHOAMI;
                elsif addres(0) = '1' then
                    -- odd sensor address = high byte of an axis:
                    -- combine with the low byte, sign-extend 16 -> 32 bit
                    axis_word <= std_logic_vector(resize(signed(data_in & low_byte), 32));
                    dest_addr <= axis_bram_addr(addres);
                else
                    -- even sensor address (STATUS_REG or low byte): remember it
                    low_byte <= data_in;
                end if;
            end if;
        end if;
    end process;

    -- outputs depend only on the current state
    spi_en     <= '1' when state = start_spi     else '0';
    next_reg   <= '1' when state = next_register else '0';
    addr_reset <= '1' when state = reset_addr    else '0';

    bram_en <= '1';
    bram_we <= "1111" when state = write_bram or state = finish else "0000";

    bram_addr <= std_logic_vector(dest_addr)   when state = write_bram else
                 std_logic_vector(ADDR_STATUS) when state = finish     else
                 (others => '0');                        -- idle: read REQUEST at 0x00

    bram_din  <= axis_word   when state = write_bram else
                 STATUS_DONE when state = finish     else
                 (others => '0');

end Behavioral;
