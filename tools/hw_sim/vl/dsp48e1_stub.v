// Behavioral DSP48E1 for Verilator: only the configuration npu_mac2 uses
// (AD = D + A registered, B, M, P registers; OPMODE P = M or P + M).
module DSP48E1 #(
    parameter A_INPUT="", B_INPUT="", USE_DPORT="", USE_MULT="", USE_SIMD="", AUTORESET_PATDET="",
    parameter [47:0] MASK=0, PATTERN=0, parameter SEL_MASK="", SEL_PATTERN="", USE_PATTERN_DETECT="",
    parameter ACASCREG=0, AREG=0, ADREG=1, ALUMODEREG=0, BCASCREG=1, BREG=1, CARRYINREG=0,
    parameter CARRYINSELREG=0, CREG=0, DREG=0, INMODEREG=0, MREG=1, OPMODEREG=0, PREG=1
) (
    input CLK, input [29:0] A, input [24:0] D, input [17:0] B, input [47:0] C, input CARRYIN,
    input [4:0] INMODE, input [3:0] ALUMODE, input [2:0] CARRYINSEL, input [6:0] OPMODE,
    input CEA1, CEA2, CEB1, CEB2, CEC, CED, CEAD, CEM, CEP, CEALUMODE, CECARRYIN, CECTRL, CEINMODE,
    input RSTA, RSTB, RSTC, RSTD, RSTM, RSTP, RSTALLCARRYIN, RSTALUMODE, RSTCTRL, RSTINMODE,
    input [29:0] ACIN, input [17:0] BCIN, input [47:0] PCIN, input CARRYCASCIN, MULTSIGNIN,
    output reg [47:0] P,
    output [29:0] ACOUT, output [17:0] BCOUT, output [47:0] PCOUT, output CARRYCASCOUT, MULTSIGNOUT,
    output [3:0] CARRYOUT, output OVERFLOW, UNDERFLOW, PATTERNDETECT, PATTERNBDETECT
);
    reg signed [24:0] ad; reg signed [17:0] b; reg signed [42:0] m;
    always @(posedge CLK) begin
        ad <= $signed(A[24:0]) + $signed(D);
        b  <= B;
        m  <= ad * b;
        if (CEP) P <= OPMODE[5] ? P + {{5{m[42]}}, m} : {{5{m[42]}}, m};
    end
endmodule
