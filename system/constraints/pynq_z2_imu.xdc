## PYNQ-Z2: LSM6DSO32 IMU on PMOD B (same pins as the original "PYNQ-Z2 v1.0.xdc")
## PMOD B pin 1 = CS, pin 2 = MISO, pin 3 = MOSI, pin 4 = SCLK
set_property -dict {PACKAGE_PIN W14 IOSTANDARD LVCMOS33} [get_ports CS]
set_property -dict {PACKAGE_PIN Y14 IOSTANDARD LVCMOS33} [get_ports MISO]
set_property -dict {PACKAGE_PIN T11 IOSTANDARD LVCMOS33} [get_ports MOSI]
set_property -dict {PACKAGE_PIN T10 IOSTANDARD LVCMOS33} [get_ports SCLK]
