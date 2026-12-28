-- Simple LSM6DSO32 SPI slave model (mode 3) for simulation only
library ieee; use ieee.std_logic_1164.all; use ieee.numeric_std.all;
entity spi_sensor_model is
  port (cs, sclk, mosi : in std_logic; miso : out std_logic;
        sample_no : in integer);  -- changes data per sample
end entity;
architecture sim of spi_sensor_model is
  type regs_t is array(0 to 127) of std_logic_vector(7 downto 0);
  signal regs : regs_t := (others => x"00");
begin
  process
    variable cmd, dat : std_logic_vector(7 downto 0);
    variable a : integer;
    variable r : regs_t;
  begin
    miso <= 'Z';
    wait until cs = '0';
    r := regs;
    r(16#0F#) := x"6C"; r(16#1E#) := x"03";
    -- data depend on sample_no
    r(16#28#) := std_logic_vector(to_unsigned((16#11# + sample_no) mod 256, 8)); r(16#29#) := x"01";
    r(16#2A#) := x"22"; r(16#2B#) := x"02";
    r(16#2C#) := x"A5"; r(16#2D#) := x"E0";
    r(16#22#) := x"33"; r(16#23#) := x"03";
    r(16#24#) := x"44"; r(16#25#) := x"84";
    r(16#26#) := x"FF"; r(16#27#) := x"FF";
    for i in 7 downto 0 loop
      wait until rising_edge(sclk) or cs = '1';
      exit when cs = '1';
      cmd(i) := mosi;
    end loop;
    if cs = '0' then
      a := to_integer(unsigned(cmd(6 downto 0)));
      for i in 7 downto 0 loop
        wait until falling_edge(sclk) or cs = '1';
        exit when cs = '1';
        if cmd(7) = '1' then miso <= r(a)(i); end if;
        wait until rising_edge(sclk) or cs = '1';
        exit when cs = '1';
        dat(i) := mosi;
      end loop;
      if cmd(7) = '0' then
        regs(a) <= dat;
        report "SPI WRITE reg 0x" & to_hstring(cmd(6 downto 0)) & " <= 0x" & to_hstring(dat);
      end if;
    end if;
    wait until cs = '1';
  end process;
end architecture;
