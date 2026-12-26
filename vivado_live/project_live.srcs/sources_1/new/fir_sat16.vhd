----------------------------------------------------------------------------------
-- Module Name: fir_sat16 - Behavioral
--
-- Saturating clamp between FIR Compiler and the BRAM writer.
--
-- FIR Compiler (Output_Width 17) puts a 17-bit signed sample, sign-extended to
-- 24 bits, on m_axis_data_tdata. The BRAM stores 16 bits, and taking only the low
-- 16 bits makes overshoot past full scale WRAP (e.g. +39608 -> -25928). This block
-- clamps instead:
--     y = min(max(x17, -32768), +32767)
-- Overshoot happens when the gyro is already at its +-250 dps limit and the
-- equiripple FIR rings above it (seen in 5 of 480 recordings).
--
-- Purely combinational: no extra latency, tvalid passes through unchanged.
-- Python model: fir_board() in py_code/apply_filters.py (np.clip of the 17-bit value).
--
-- Block design: fir_compiler_0/m_axis_data_tdata -> din,  dout -> BRAM writer data_in
----------------------------------------------------------------------------------

library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;

entity fir_sat16 is
    generic (
        IN_W   : integer := 24;    -- tdata width of FIR Compiler (byte padded)
        DATA_W : integer := 17     -- Output_Width of FIR Compiler
    );
    port (
        din  : in  std_logic_vector(IN_W - 1 downto 0);
        dout : out std_logic_vector(15 downto 0)
    );
end fir_sat16;

architecture Behavioral of fir_sat16 is
    constant MAX16 : signed(DATA_W - 1 downto 0) := to_signed( 32767, DATA_W);
    constant MIN16 : signed(DATA_W - 1 downto 0) := to_signed(-32768, DATA_W);
    signal x : signed(DATA_W - 1 downto 0);
begin
    x <= signed(din(DATA_W - 1 downto 0));

    dout <= std_logic_vector(MAX16(15 downto 0)) when x > MAX16 else
            std_logic_vector(MIN16(15 downto 0)) when x < MIN16 else
            std_logic_vector(x(15 downto 0));
end Behavioral;
