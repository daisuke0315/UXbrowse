# 座標系定義

ViewSync Builderの生成処理もDICOM LPS/mmを正準座標とし、カメラ姿勢は`T_camera_from_CT_LPS`で保存する。初期SfMからのSim(3)と最終BAを区別する。[生成側の座標契約](../ViewSyncBuilder/docs/implementation.md)。
Builder 0.3.0のCTメッシュPLY/OBJはLPS/mm。GLBはルート行列で`0.001×(-X,Z,Y)`へ変換したY-up/mで、正逆行列を成果物へ保存する。Builder内では逆変換して表示する。既存ビューアへ直接読み込む場合はこの変換の扱いが必要で、LPS/mmのOBJと同じ数値座標と解釈しない。

## 基本規約

3DGSは生成済み座標を保持して読み込む。独立版ViewSync BuilderのCT拘束GS出力はDICOM LPS/mmで、`scene_transform.json`が恒等変換であることを生成側が検査する。GSはGLB用のY-up/m変換を適用しない。GS読込時も自動反転・自動中心移動をしない。Sparkの拡張座標表現（float32）を使い、表示用の量子化による位置精度低下を避ける。写真のみの生成結果や外部GSは座標・単位をCTへ整合してから使用する。

- Volumeは一次元TypedArrayで保持し、論理順序は`volume[z][y][x]`です。
- `x`は画像の列、`y`は行、`z`は物理位置順のスライスです。
- インデックスは`z * width * height + y * width + x`です。
- 長さの単位はmm、Three.jsの1 world unitも1 mmです。

## DICOM患者座標

- `origin`：先頭voxel中心の`Image Position Patient`
- `direction`：row、column、slice方向を列ベクトルに持つ3×3行列
- `spacing`：`[columnSpacing, rowSpacing, sliceSpacing]`
- slice方向：`cross(rowDirection, columnDirection)`
- slice順：`dot(Image Position Patient, sliceDirection)`で並べ替えます。

## voxel座標への変換

```text
relative = worldPoint - origin
oriented = inverse(direction) * relative
voxel = oriented / spacing
```

- `origin`はvoxelの角ではなく中心です。
- Volumeの中心範囲は`(dimensions - 1) * spacing`で計算します。

## MPR平面

```text
n = normalize(target - eye)
u = normalize(cross(up, n))
v = normalize(cross(n, u))
center = target + normalOffset * n
```

- `u`は画面横、`v`は画面縦、`n`は断面法線です。
- `up`と`n`が平行に近い場合は代替upを使用します。
- 画素中心は`center + offsetU * u + offsetV * v`で求めます。

## Three.jsとの対応

- 既定の`threeToDicomMatrix`は恒等変換です。
- 点の変換には平行移動を含め、方向ベクトルの変換には含めません。
- カメラの画面上方向は`camera.quaternion`を反映して求めます。
- 座標整合済みモデルは`Scale = 1`、位置・回転を`0`のまま読み込みます。
- X／Y／Z反転は確認用の手動補正であり、正しい座標整合の代替ではありません。

設定値は[`src/config/viewerConfig.js`](../src/config/viewerConfig.js)で管理します。

ViewSync BuilderのCT欠損補間は、元DICOMのIPP/IOPから求めたLPS/mm格子の内部にだけ断面を追加する。元断面の位置とHUは保持し、補間位置・両端元断面・重みを記録する。補間影響を受けるGCP/評価点は、元断面由来の点と区別する。[現行設計](../ViewSyncBuilder/docs/implementation.md)。


## Builder出力フォルダ（2026-11-14・現行仕様）
ファイルメニュー「DICOM / Builder出力フォルダ」でViewSync Builderの一式フォルダを選択できる。viewsync-bundle.jsonを検証し、ct.mhaと選択モデルを連続して開く。元DICOMはDICOM/に保持する。CTは選択モデル範囲へ1 voxelの余白付きで自動切り出しされる。画素値・spacing・方向を保持し、原点だけを元gridの切り出し位置へ移すため、モデルとDICOM LPS/mmで一致する。manifestのct.metadataは切り出し後、ct.source_metadataは実行時CT原本の情報、ct.cropは元gridでの切り出し範囲を表す。補間位置は切り出し後indexと元indexを記録し、実行時QCを同梱する。DICOM/は全シリーズの原本保管用で、表示には切り出し済みct.mhaを使う。3DGS PLY、Sparse/Dense点群PLY、メッシュPLY、テクスチャGLBを種類別に読み分ける。座標はすべてDICOM LPS/mm。手動の軸反転・移動・倍率は一式を開く際にリセットする。フォルダ内の相対参照だけを許可し、未対応schema、欠落ファイル、不正座標は読み込み前に拒否する。従来のDICOMフォルダ読込は継続する。

通常のBuilder GLBはY-up/mだが、一式出力のGLBには逆変換の親ノードが追加されLPS/mmになる。形状・テクスチャ・GS属性は再生成しない。Sparse/DenseのPLYは一式読込経由で点群として扱い、手動GSファイル入力は3DGS専用のまま。出力・読込の成功は精度保証ではなく、GS幾何精度や独立TRE未検証は未検証として扱う。
