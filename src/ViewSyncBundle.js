// Local folder contract shared with ViewSync Builder. Never resolve network URLs.
function localPath(value) {
  if (typeof value !== 'string' || !value || /[\\\0:?#]/.test(value) || value.split('/').some(part => !part || part === '.' || part === '..')) throw new Error('一式内のファイル参照が不正です');
  return value;
}
export async function resolveBuilderBundle(fileList) {
  const files=[...fileList], manifests=files.filter(file => file.name==='viewsync-bundle.json');
  if (!manifests.length) return null;
  if (manifests.length!==1) throw new Error('Builderの一式フォルダを1つ選択してください');
  const source=manifests[0], path=source.webkitRelativePath || source.name, prefix=path.slice(0,-source.name.length);
  if (source.size>2*1024*1024) throw new Error('一式manifestが大きすぎます');
  const manifest=JSON.parse(await source.text());
  if (manifest.format!=='viewsync-bundle' || manifest.schema_version!==1 || manifest.coordinate_system!=='DICOM_LPS' || manifest.unit!=='mm') throw new Error('未対応のBuilder一式形式、またはCT座標・単位が不正です');
  const kind=manifest.model?.kind;
  if (!['gaussian','texture','mesh','dense','sparse'].includes(kind)) throw new Error('未対応のモデル種類です');
  const modelPath=localPath(manifest.model.file), ctPath=localPath(manifest.ct?.file);
  if (!ctPath.endsWith('.mha') || !modelPath.endsWith(kind==='texture'?'.glb':'.ply')) throw new Error('モデル・CTの形式が一式の指定と一致しません');
  const find=relative => {
    const matches=files.filter(file => (file.webkitRelativePath || file.name)===prefix+relative);
    if (matches.length!==1 || !matches[0].size) throw new Error(`一式のファイルがないか重複しています: ${relative}`);
    return matches[0];
  };
  return {manifest,ct:find(ctPath),model:find(modelPath)};
}
export function validateBundleVolume(bundle,volume) {
  const expected=bundle.manifest.ct.metadata, actual=volume.metadata, affine=expected?.affine;
  if (!Array.isArray(affine) || affine.length!==4 || affine.some(row => !Array.isArray(row) || row.length!==4 || row.some(x=>!Number.isFinite(x)))
      || !Array.isArray(expected.dimensions) || expected.dimensions.length!==3 || expected.dimensions.some((x,i)=>x!==actual.dimensions[i])) throw new Error('一式CTの寸法・座標情報が不正です');
  for (let row=0;row<4;row++) for (let col=0;col<4;col++) {
    const value=row===3?(col===3?1:0):col===3?actual.origin[row]:actual.direction[row*3+col]*actual.spacing[col];
    if (Math.abs(value-affine[row][col])>1e-6) throw new Error('CTファイルと一式の座標が一致しません');
  }
}
