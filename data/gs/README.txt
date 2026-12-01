ViewSyncの「GS」ボタンで、model.ply.gzを展開し、ct.mhaと一緒に読み込みます。
model.ply.gzは元model.plyの可逆gzip圧縮です。展開後のSHA256はviewsync-bundle.jsonのmodel.sha256と同一です。
この5ファイルは公開デモ用のGit管理対象です。元model.plyはローカルに保持し、Gitには含めません。
手動の「DICOM / Builder出力フォルダ」では元model.plyを含むBuilder出力フォルダを選択してください。
モデルとCTはDICOM LPS / mmです。モデル範囲へ切り出した補間済みCTはct.mhaです（1 voxel余白、元解像度・画素値を保持）。元DICOMはこの公開フォルダに含めず、元のBuilder出力に保持します。
補間位置と元DICOMハッシュはviewsync-bundle.json、品質評価はmodel-info.jsonを参照してください。
GSの幾何精度と独立評価TREの未検証は、出力後も未検証です。
