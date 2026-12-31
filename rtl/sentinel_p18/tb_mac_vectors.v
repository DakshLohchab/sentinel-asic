// Self-checking testbench sweeping real Q31 dyadic requantizer vectors exported by gen_rtl_vectors.py
`timescale 1ns/1ps

module tb_mac_vectors;
    reg               clk = 1'b0;
    reg               rst_n = 1'b0;
    reg               req_en = 1'b0;
    reg  signed [31:0] req_acc_in = 32'sd0;
    reg  signed [31:0] req_m = 32'sd0;
    reg  [4:0]        req_shift = 5'd0;
    reg               req_unsigned_out = 1'b0;
    wire signed [31:0] acc_out;
    wire              req_valid;
    wire signed [9:0] req_out;

    always #5 clk = ~clk;

    mac_pe_2x dut (
        .clk              (clk),
        .rst_n            (rst_n),
        .mac_en           (1'b0),
        .acc_clear        (1'b0),
        .acc_load_bias    (1'b0),
        .act_is_unsigned  (1'b0),
        .bias_in          (32'sd0),
        .act0             (8'd0),
        .act1             (8'd0),
        .w0               (8'sd0),
        .w1               (8'sd0),
        .acc_out          (acc_out),
        .req_en           (req_en),
        .req_acc_in       (req_acc_in),
        .req_m            (req_m),
        .req_shift        (req_shift),
        .req_unsigned_out (req_unsigned_out),
        .req_valid        (req_valid),
        .req_out          (req_out)
    );

    integer fd, rc, n_vec, errors;
    reg [31:0] v_acc, v_m;
    reg [7:0]  v_sh, v_uo;
    reg [15:0] v_exp;
    reg signed [9:0] exp_s;

    reg [2047:0] vec_path;

    initial begin
        n_vec = 0; errors = 0;
        if (!$value$plusargs("VEC_FILE=%s", vec_path))
            vec_path = "/tmp/sentinel_rtl_vecs/mac_req_vectors.hex";
        fd = $fopen(vec_path, "r");
        if (fd == 0) $fatal(1, "Could not open %0s", vec_path);
        #20 rst_n = 1'b1;
        while (!$feof(fd)) begin
            rc = $fscanf(fd, "%h %h %h %h %h\n", v_acc, v_m, v_sh, v_uo, v_exp);
            if (rc == 5) begin
                exp_s = v_exp[9:0];
                @(negedge clk);
                req_en           = 1'b1;
                req_acc_in       = $signed(v_acc);
                req_m            = $signed(v_m);
                req_shift        = v_sh[4:0];
                req_unsigned_out = v_uo[0];
                @(posedge clk);
                #1;
                if (!req_valid || req_out !== exp_s) begin
                    $display("FAIL vec #%0d: acc=%0d m=%0d sh=%0d uo=%0d got=%0d exp=%0d",
                             n_vec, $signed(v_acc), $signed(v_m), v_sh[4:0], v_uo[0], req_out, exp_s);
                    errors = errors + 1;
                end
                n_vec = n_vec + 1;
            end
        end
        $fclose(fd);
        if (n_vec == 0 || errors != 0)
            $fatal(1, "FAIL tb_mac_vectors: n_vec=%0d errors=%0d", n_vec, errors);
        $display("PASS tb_mac_vectors: %0d/%0d real Q31 requant vectors BIT-EXACT!", n_vec, n_vec);
        $finish;
    end
endmodule
