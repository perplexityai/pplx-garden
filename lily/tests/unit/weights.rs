use super::*;

#[test]
fn q8_is_required_only_for_the_two_checkpoint_exceptions() {
    assert_eq!(
        expected_projection_bits(&["language_model.model.layers.0.mlp.gate"]),
        8
    );
    assert_eq!(
        expected_projection_bits(&[
            "language_model.model.layers.39.mlp.shared_expert_gate"
        ]),
        8
    );
    assert_eq!(
        expected_projection_bits(&[
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj"
        ]),
        4
    );
    assert_eq!(
        expected_projection_bits(&["language_model.model.layers.3.self_attn.q_proj"]),
        4
    );
    assert_eq!(
        expected_projection_bits(&[
            "language_model.model.layers.0.mlp.gate",
            "language_model.model.layers.0.mlp.shared_expert_gate",
        ]),
        4
    );
}

const EMBED: &str = "language_model.model.embed_tokens";

// writes a checkpoint whose .weight is shape [1, 8] u32 (32 bytes) but whose data_offsets span weight_bytes
fn write_ckpt(tag: &str, weight_bytes: usize) -> std::path::PathBuf {
    use std::io::Write;
    let dir = std::env::temp_dir()
        .join(format!("lily-weights-test-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (w0, w1) = (0, weight_bytes);
    let header = format!(
        r#"{{"{EMBED}.weight":{{"dtype":"U32","shape":[1,8],"data_offsets":[{w0},{w1}]}},"{EMBED}.scales":{{"dtype":"BF16","shape":[1,1],"data_offsets":[{w1},{}]}},"{EMBED}.biases":{{"dtype":"BF16","shape":[1,1],"data_offsets":[{},{}]}}}}"#,
        w1 + 2,
        w1 + 2,
        w1 + 4
    );
    let mut f = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();
    // marker bytes first, the rest is a sparse hole
    f.write_all(&vec![0xA5u8; weight_bytes.min(4096)]).unwrap();
    f.set_len((8 + header.len() + weight_bytes + 4) as u64).unwrap();
    dir
}

fn load_embed(ctx: &MetalContext, dir: &std::path::Path) -> Result<QuantWeights> {
    let loader = Loader {
        ctx,
        ckpt: Checkpoint::open(dir)?,
        quant: QuantizationConfig { group_size: 64, bits: 4 },
        skip_prefixes: MLX_SKIP_PREFIXES,
        consumed: RefCell::new(HashSet::new()),
    };
    loader.linear(&[EMBED], 64)
}

#[test]
fn well_formed_projection_loads() {
    let dir = write_ckpt("ok", 32);
    let ctx = MetalContext::new().unwrap();
    let w = load_embed(&ctx, &dir).unwrap();
    assert_eq!(w.codes.buffer().length(), 32);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn oversized_data_offsets_are_rejected() {
    let ctx = MetalContext::new().unwrap();
    for (tag, bytes) in [("small", 4096), ("large", 256 << 20)] {
        let dir = write_ckpt(tag, bytes);
        let err =
            load_embed(&ctx, &dir).err().expect("malformed checkpoint must not load");
        let msg = format!("{err:#}");
        assert!(msg.contains("needs 32 bytes"), "unexpected error: {msg}");
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn data_offsets_past_end_of_file_are_rejected() {
    let dir = write_ckpt("eof", 32);
    let path = dir.join("model.safetensors");
    let len = std::fs::metadata(&path).unwrap().len();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(len - 1)
        .unwrap();
    let err = Checkpoint::open(&dir).err().expect("truncated checkpoint must not open");
    assert!(format!("{err:#}").contains("exceed the"), "unexpected error: {err:#}");
    std::fs::remove_dir_all(dir).unwrap();
}
