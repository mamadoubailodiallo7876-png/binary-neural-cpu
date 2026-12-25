`timescale 1ns/1ps
module tb_div32_seq;
    reg clk = 0, rst = 1, start = 0;
    reg [31:0] dividend, divisor;
    wire busy, done;
    wire [31:0] quotient, remainder;

    always #1.43 clk = ~clk;

    div32_seq dut (
        .clk(clk), .rst(rst), .start(start),
        .dividend(dividend), .divisor(divisor),
        .busy(busy), .done(done),
        .quotient(quotient), .remainder(remainder)
    );

    integer pass = 0, total = 0;
    task check_div;
        input [31:0] a, b;
        reg [31:0] exp_q, exp_r;
        begin
            exp_q = (b == 0) ? 32'd0 : (a / b);
            exp_r = (b == 0) ? a     : (a % b);
            @(negedge clk);
            dividend = a; divisor = b; start = 1;
            @(posedge clk);
            @(negedge clk);
            start = 0;
            wait (done == 1'b1);
            total = total + 1;
            if (quotient == exp_q && remainder == exp_r) pass = pass + 1;
            else $display("FAIL: %0d / %0d -> got (%0d, %0d), exp (%0d, %0d)", a, b, quotient, remainder, exp_q, exp_r);
            @(posedge clk);
        end
    endtask

    initial begin
        #6; rst = 0;
        check_div(32'd1071,       32'd462);
        check_div(32'd4294967295, 32'd1);
        check_div(32'd4294967295, 32'd4294967295);
        check_div(32'd4294967295, 32'd65535);
        check_div(32'd1234567890, 32'd98765);
        check_div(32'd0,          32'd12345);
        check_div(32'd999999,     32'd1000000);
        check_div(32'd3628800,    32'd720);
        $display("=== VERDICT DIVISEUR SÉQUENTIEL 32-BIT : %0d/%0d PASS ===", pass, total);
        $finish;
    end
endmodule
