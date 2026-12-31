// Self-checking testbench verifying g4b_hp_env.v bit-exact on real train-split Speech Commands V2 PCM
`timescale 1ns/1ps

module tb_g4b_real_wav;
    reg         clk = 1'b0;
    reg         rst_n = 1'b0;
    reg         sample_valid = 1'b0;
    reg  signed [15:0] sample_in = 16'sd0;
    wire        frame_valid;
    wire [23:0] frame_env;
    wire        live_out;
    wire        cold_start_pulse;
    wire [7:0]  hang_timer;
    wire [1:0]  high_streak;

    always #5 clk = ~clk;

    g4b_hp_env dut (
        .clk               (clk),
        .rst_n             (rst_n),
        .sample_valid      (sample_valid),
        .sample_in         (sample_in),
        .thresh_floor_q24  (24'd500),
        .thresh_margin_q24 (24'd2517),
        .frame_valid       (frame_valid),
        .frame_env         (frame_env),
        .live_out          (live_out),
        .cold_start_pulse  (cold_start_pulse),
        .hang_timer        (hang_timer),
        .high_streak       (high_streak)
    );

    integer fd_p, fd_e, rc_p, rc_e, n_frames, errors, i, live_frames;
    reg [15:0] smp;
    reg [23:0] exp_env;

    initial begin
        n_frames = 0; errors = 0; live_frames = 0;
        fd_p = $fopen("/tmp/sentinel_rtl_vecs/g4b_pcm.hex", "r");
        fd_e = $fopen("/tmp/sentinel_rtl_vecs/g4b_env_exp.hex", "r");
        if (fd_p == 0 || fd_e == 0) $fatal(1, "Missing g4b vector files");
        #20 rst_n = 1'b1;
        while (!$feof(fd_p)) begin
            for (i = 0; i < 256; i = i + 1) begin
                rc_p = $fscanf(fd_p, "%h\n", smp);
                if (rc_p == 1) begin
                    @(negedge clk);
                    sample_valid = 1'b1;
                    sample_in    = $signed(smp);
                    @(posedge clk);
                    #1;
                    if (frame_valid) begin
                        rc_e = $fscanf(fd_e, "%h\n", exp_env);
                        if (rc_e != 1 || frame_env !== exp_env) begin
                            $display("FAIL frame %0d: rtl=%0d exp=%0d", n_frames, frame_env, exp_env);
                            errors = errors + 1;
                        end
                        if (live_out) live_frames = live_frames + 1;
                        n_frames = n_frames + 1;
                    end
                end
            end
        end
        $fclose(fd_p);
        $fclose(fd_e);
        if (n_frames == 0 || errors != 0)
            $fatal(1, "FAIL tb_g4b_real_wav: frames=%0d errors=%0d", n_frames, errors);
        $display("PASS tb_g4b_real_wav: %0d/%0d real speech WAV frames BIT-EXACT (live_frames=%0d)", n_frames, n_frames, live_frames);
        $finish;
    end
endmodule
