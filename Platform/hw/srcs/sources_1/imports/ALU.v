//-----------------------------------------------------------------
// ALU
//-----------------------------------------------------------------
module ALU(
    input  [31:0] InA,
    input  [31:0] InB,
    input         Cin,
    input  [2:0]  Oper,
    input         invA,
    input         invB,
    input         Sign,
    output [31:0] Out,
    output        Ofl,
    output        Zero
);

wire [31:0] shift_out; 
wire [31:0] invertA, invertB, A, B;
wire signA, signB, sign_result;
wire sign_ofl, unsign_ofl;

reg [31:0] result;
reg Ofl_result, Zero_result;

// Shift amount straight from InB (timing, 100 MHz): invB is only set for the
// adder operations (SUB, SLT; see ALU_top.v), so for a shift B == InB, but
// taking B[4:0] put the negation's carry chain in front of the shifter.
ALU_barrel_shifter shifter(
    .In(A),
    .ShAmt(InB[4:0]),
    .Oper(Oper[1:0]),
    .Out(shift_out)
);

// First Bit of A, B, result
assign signA = A[31];
assign signB = B[31];
assign sign_result = result[31];

// Inverter
assign invertA = ~InA + 1;
assign invertB = ~InB + 1;
assign A = (invA)?invertA:InA;
assign B = (invB)?invertB:InB;

// Overflow Detection
assign sign_ofl = (~signA & ~signB & sign_result) | (signA & signB & ~sign_result);
assign unsign_ofl = (signA & signB) | (signA & ~sign_result) | (signB & ~sign_result); 

// Result Assign
assign Out = result;
assign Ofl = Ofl_result; 
assign Zero = Zero_result;

// A + B for invB = 1 is A + ~InB + 1: one carry chain with invB as carry-in
// instead of negating InB first (two chains in series; timing, 100 MHz).
wire [31:0] add_b = InB ^ {32{invB}};

always @(*)begin
    case(Oper)
        3'b100: result = A + add_b + {31'h0, Cin} + {31'h0, invB};
        3'b101: result = A & B;
        3'b110: result = A | B;
        3'b111: result = A ^ B;
        default: result = shift_out;
    endcase

    case (Oper)
        3'b100:  Ofl_result = (Sign)?sign_ofl:unsign_ofl;
        default: Ofl_result = 1'b0;
    endcase
    
    Zero_result = (Out == 32'b0);
end

endmodule
