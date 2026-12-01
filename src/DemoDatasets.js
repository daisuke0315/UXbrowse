export const DEMO_DATASETS = Object.freeze({
  mikan: {
    id: "mikan", name: "みかん", mprDistance: 300,
    modelFileName: "mikan.glb", volumeFileName: "mikan-volume.mha",
    glbUrl: "./data/mikan/mikan.glb?v=1",
    mhaUrl: "./data/mikan/volume_preprocessed.mha.gz?v=model-bounds-2",
    mhaFallbackUrl: "./data/mikan/volume_preprocessed.model-bounds.mha?v=model-bounds-1",
  },
  banana: {
    id: "banana", name: "バナナ", mprDistance: 300,
    modelFileName: "banana.glb", volumeFileName: "banana-volume.mha",
    glbUrl: "./data/banana/banana.glb?v=1",
    mhaUrl: "./data/banana/volume_preprocessed.mha.gz?v=model-bounds-1",
    mhaFallbackUrl: "./data/banana/volume_preprocessed.model-bounds.mha?v=model-bounds-1",
  },
  all: {
    id: "all", name: "all", mprDistance: 300,
    modelFileName: "all.glb", volumeFileName: "all-volume.mha",
    glbUrl: "./data/all/all.glb?v=1",
    mhaUrl: "./data/all/volume_preprocessed.model-bounds.mha?v=model-bounds-1",
    mhaCompressed: false,
  },
  "260911": {
    id: "260911", name: "MESH", mprDistance: 300,
    modelFileName: "260108-3.glb", volumeFileName: "260911-volume.mha",
    glbUrl: "./data/260911/260108-3.glb?v=1",
    mhaUrl: "./data/260911/volume_preprocessed.model-bounds.mha.gz?v=1",
    mhaFallbackUrl: "./data/260911/volume_preprocessed.model-bounds.mha?v=1",
  },
  gs: {
    id: "gs", name: "GS", mprDistance: 300,
    bundleUrl: "./data/gs/viewsync-bundle.json",
    modelGzip: true,
  },
});

export async function fetchDemoBundleFiles(demo, pageUrl, fetchBuffer, decompressGzip) {
  const base = new URL(".", new URL(demo.bundleUrl, pageUrl));
  return Promise.all(["viewsync-bundle.json", "model.ply", "ct.mha"].map(async name => {
    const compressed = name === "model.ply" && demo.modelGzip;
    const bytes = await fetchBuffer(new URL(compressed ? `${name}.gz` : name, base));
    return new File([compressed ? await decompressGzip(bytes) : bytes], name);
  }));
}
