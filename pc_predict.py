"""ProtiCelli prediction runner for the challenge: reference channels + FASTA -> 512x512 uint8 protein PNG.

usage: pc_predict.py --inputs-manifest MANIFEST.json --weights BUNDLE --output DIR [--steps 50] [--batch-size 4]

The weights bundle (see pc_make_weights.py) holds the ProtiCelli checkpoint and VAE plus a protein index:
  seq2gene.json   sha256 of an Ensembl protein sequence -> gene names (exact test-sequence lookup)
  vocab.json      ProtiCelli's protein vocabulary and, for proteins outside it, the nearest ones by
                  ESM-2 similarity and HPA localization annotation (same scheme as our U-Net line)
Each test FASTA carries only a random header, so the protein is resolved by sequence:
  1. exact sequence match -> gene name, if that gene is in ProtiCelli's vocabulary;
  2. otherwise the precomputed nearest vocabulary protein for that gene;
  3. otherwise the nearest vocabulary protein by ESM-2 embedding of the sequence itself.
Seeds default to the clock, as the organizers request, so repeated runs of a cell differ.
"""
import argparse, hashlib, json, os, sys, tarfile, tempfile, time, zipfile
import numpy as np
from PIL import Image

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here]


def read_fasta(path):
    seqs, cur = [], []
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur)); cur = []
        elif line:
            cur.append(line)
    if cur:
        seqs.append("".join(cur))
    if not seqs:
        raise ValueError(f"no sequence in {path}")
    return seqs


def seq_key(seq):
    return hashlib.sha256(seq.strip().upper().replace("*", "").encode()).hexdigest()


def unpack(bundle, dest):
    if os.path.isdir(bundle):
        return bundle
    if tarfile.is_tarfile(bundle):
        with tarfile.open(bundle) as t:
            t.extractall(dest, filter="data")
    elif zipfile.is_zipfile(bundle):
        with zipfile.ZipFile(bundle) as z:
            z.extractall(dest)
    else:
        raise ValueError(f"weights bundle is neither tar nor zip: {bundle}")
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-manifest", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--guidance", type=float, default=1.0,
                    help="classifier-free guidance strength; 1.0 = ProtiCelli's stock sampler")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.output, exist_ok=True)
    records = json.load(open(a.inputs_manifest))

    import torch
    import pc_cfg
    from proticelli import Model
    pc_cfg.patch(a.guidance)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tmp = tempfile.TemporaryDirectory()
    b = unpack(a.weights, tmp.name)
    seq2gene = json.load(open(os.path.join(b, "seq2gene.json")))
    vocab = json.load(open(os.path.join(b, "vocab.json")))  # {"names": [...], "nearest": {gene: name}}
    known = set(vocab["names"])
    model = Model(checkpoint_dir=os.path.join(b, "checkpoint"), vae_dir=os.path.join(b, "vae"), device=dev)

    esm_tab, esm_model = vocab.get("esm"), []

    def by_esm(fasta):
        """Nearest vocabulary protein by ESM-2 embedding; used when the sequence is unknown to Ensembl."""
        if not esm_tab:
            return vocab["default"]
        if not esm_model:
            from esm_util import ESM
            esm_model.append(ESM(os.environ.get("CM4AI_ESM_DIR") or esm_tab["model"], device=dev))
        v = (esm_model[0].embed_records(read_fasta(fasta)) - np.array(esm_tab["mu"])) / np.array(esm_tab["sd"])
        v = (v / np.linalg.norm(v)).astype(np.float32)
        sims = np.asarray(esm_tab["vec"], np.float32) @ v
        return esm_tab["names"][int(np.argmax(sims))]

    cache, stats = {}, {"exact": 0, "nearest": 0, "esm": 0}

    def protein_of(fasta):
        keys = tuple(sorted(seq_key(s) for s in read_fasta(fasta)))
        if keys not in cache:
            genes = [g for k in keys for g in seq2gene.get(k, [])]
            hit = next((g for g in genes if g in known), None)
            if hit:
                stats["exact"] += 1; cache[keys] = hit
            else:
                near = next((vocab["nearest"][g] for g in genes if g in vocab["nearest"]), None)
                if near:
                    stats["nearest"] += 1; cache[keys] = near
                else:
                    stats["esm"] += 1; cache[keys] = by_esm(fasta)
        return cache[keys]

    seed0 = int(os.environ.get("CM4AI_SEED") or time.time_ns()) % (2**31 - 1)
    n = 0
    for s in range(0, len(records), a.batch_size):
        batch = records[s:s + a.batch_size]
        refs, names = [], []
        for r in batch:
            ch = [np.asarray(Image.open(r[c]), np.float32) / 255
                  for c in ("microtubules_image", "nucleus_image", "er_image")]
            refs.append(np.stack(ch, -1)); names.append(protein_of(r["fasta_file"]))
        res = model.predict(refs, names, num_inference_steps=a.steps, batch_size=len(batch),
                            seed=(seed0 + s) % (2**31 - 1), show_progress=False, input_range="unit")
        for r, img in zip(batch, res.images):
            img = np.asarray(img, np.float32)
            # ProtiCelli returns [0,1] floats that can overshoot 1; always rescale, then clip.
            # A max-based heuristic turned any overshooting image into a black PNG.
            img = img * 255
            Image.fromarray(np.clip(np.rint(img), 0, 255).astype(np.uint8), mode="L").save(
                os.path.join(a.output, f"{r['prediction_id']}.png"))
        n += len(batch)
    print(f"wrote {n} predictions in {time.time() - t0:.1f}s on {dev}; protein lookup over {len(cache)} "
          f"distinct FASTA: {stats}; seed {seed0}; guidance {a.guidance}", flush=True)


if __name__ == "__main__":
    main()
