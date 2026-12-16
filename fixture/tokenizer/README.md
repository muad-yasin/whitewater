# Fixture tokenizer vocabulary

Self-authored 256-byte vocabulary for Megatron-LM core_v0.20.0's TikTokenizer
(vocab_size 1256 = 256 byte tokens + 1000 special tokens, pattern v2). No
restricted corpus text is included (W3). This is the 'team tokenizer' the
fixture spec records; the replica invokes Megatron's preprocess_data.py as an
external subprocess with it.
