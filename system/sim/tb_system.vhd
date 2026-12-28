-- System testbench of the IMU interface:
-- CTRL + BRAM_write + Address_handler (Addr_Counter, Addr_ctrl, fsm_intr)
-- + dual-port BRAM model + LSM6DSO32 SPI model + a simple "CPU" that uses
-- the same mailbox protocol as helloworld.c.
-- Run: GHDL (--std=08 -fsynopsys) or Vivado as simulation source, 20 ms.
library ieee; use ieee.std_logic_1164.all; use ieee.numeric_std.all;
entity tb_system is end entity;
architecture sim of tb_system is
  signal clk : std_logic := '0';
  signal aresetn : std_logic := '0';
  signal rst : std_logic;
  signal cs, sclk, mosi, miso : std_logic;
  signal data1, addr8 : std_logic_vector(7 downto 0);
  signal data_ready, spi_en, next_reg, addr_reset, intr, arst : std_logic;
  signal cnt : std_logic_vector(3 downto 0);
  signal bram_addr, bram_din, bram_dout : std_logic_vector(31 downto 0) := (others=>'0');
  signal bram_din17 : std_logic_vector(16 downto 0);
  signal bram_addr30 : std_logic_vector(29 downto 0);
  signal bram_we4 : std_logic_vector(3 downto 0); signal bram_we0 : std_logic;
  type mem_t is array(0 to 2047) of std_logic_vector(31 downto 0);
  signal mem : mem_t := (others => (others => '0'));
  signal cpu_we : std_logic := '0'; signal cpu_addr : integer := 0; signal cpu_din : std_logic_vector(31 downto 0);
  signal sample_no : integer := 0;
begin
  clk <= not clk after 5 ns;
  rst <= not aresetn; bram_we0 <= bram_we4(0);
  arst <= rst or addr_reset;
  u_ctrl : entity work.CTRL generic map(HALF_PERIOD=>25) port map(data1=>data1, data_ready=>data_ready, cs=>cs, SCLK=>sclk, MOSI=>mosi,
     clk=>clk, rst=>rst, en=>spi_en, addr1=>addr8, MISO=>miso);
  u_bw : entity work.BRAM_write port map(next_reg=>next_reg, spi_en=>spi_en, addr_reset=>addr_reset,
     bram_we=>bram_we4, bram_din=>bram_din, bram_addr=>bram_addr, bram_en=>open, addres=>addr8, rst=>rst, clk=>clk,
     data_in=>data1, data_ready=>data_ready, bram_dout=>bram_dout);
  u_fsm : entity work.fsm_intr port map(clk=>clk, rst=>arst, strobe=>next_reg, intr=>intr);
  u_cnt : entity work.Addr_Counter port map(clk=>clk, rst=>arst, en=>intr, addr=>cnt);
  u_rom : entity work.Addr_ctrl port map(clk=>clk, addr=>cnt, dout=>addr8);
  u_sens : entity work.spi_sensor_model port map(cs=>cs, sclk=>sclk, mosi=>mosi, miso=>miso, sample_no=>sample_no);
  -- dual port BRAM, port B (FPGA) sync read, write-first; port A simplified CPU writes
  process(clk) begin
    if rising_edge(clk) then
      if bram_we0 = '1' then
        mem(to_integer(unsigned(bram_addr(12 downto 2)))) <= bram_din;
        bram_dout <= bram_din;
        report "BRAM WRITE @0x" & to_hstring(bram_addr(7 downto 0)) & " = 0x" & to_hstring(bram_din);
      else
        bram_dout <= mem(to_integer(unsigned(bram_addr(12 downto 2))));
      end if;
      if cpu_we = '1' then mem(cpu_addr/4) <= cpu_din; end if;
    end if;
  end process;
  -- "CPU"
  process
    procedure cpu_write(a : integer; d : std_logic_vector(31 downto 0)) is begin
      wait until falling_edge(clk); cpu_addr <= a; cpu_din <= d; cpu_we <= '1';
      wait until falling_edge(clk); cpu_we <= '0';
    end procedure;
  begin
    wait for 100 ns; aresetn <= '1';
    wait for 3 ms;
    for s in 0 to 1 loop
      sample_no <= s;
      cpu_write(8, x"00000000");
      cpu_write(0, x"00000001");
      report "CPU: request " & integer'image(s);
      wait until mem(2)(31) = '1' for 5 ms;
      cpu_write(0, x"00000000");
      report "CPU: STATUS=0x" & to_hstring(mem(2)) & " WHOAMI=0x" & to_hstring(mem(3)) &
        " AX=" & integer'image(to_integer(signed(mem(4)))) & " AY=" & integer'image(to_integer(signed(mem(5)))) &
        " AZ=" & integer'image(to_integer(signed(mem(6)))) & " GX=" & integer'image(to_integer(signed(mem(7)))) &
        " GY=" & integer'image(to_integer(signed(mem(8)))) & " GZ=" & integer'image(to_integer(signed(mem(9))));
      wait for 200 us;
    end loop;
    report "DONE" severity failure;
  end process;
end architecture;
