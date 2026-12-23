# ViewSync

CT断面画像（MPR）と可視光3Dモデルを、ブラウザ上で重ねて観察するための研究開発用ビューアです。

## 概要

- 3Dモデルをメイン画面、MPRをサブ画面として表示します。
- カメラの視線に連動した断面、またはAxial・Coronal・Sagittal固定断面を表示できます。
- MPRより手前のモデルを透過し、外観と内部構造の位置関係を確認できます。
- DICOM・MHA・GLB・OBJ・3D Gaussian Splatting（3DGS）をブラウザ内で読み込みます。
- 読み込んだデータを外部サーバーへ送信しません。
- ブラウザビューア本体は、あらかじめ整合されたCTと3Dモデルを観察します。生成・CT拘束最適化は別アプリの[ViewSync Builder（開発中）](ViewSyncBuilder/README.md)で扱います。

## オンラインデモ

- [ViewSyncを開く](https://daisuke0315.github.io/UXbrowse/)
- 画面左上のViewSyncロゴ横に最終更新日を表示します。ブラウザビューアを公開する際は `index.html` の更新日も日本時間の日付で更新します。
- 初回は「みかん」デモを自動で読み込みます。
- 画面左上の「みかん」「バナナ」「MESH」「GS」ボタンでデモを切り替えられます。「MESH」は従来の260911の表示名です。「GS」は同梱したBuilder出力のGSとMHAを一緒に開きます。
- デモの注視点距離は300 mmです。
- 初回表示は3DモデルとCTデータの読み込みに時間がかかる場合があります。

## 主な機能

- DICOM CTシリーズと単一MHAボリュームの読み込み
- GLB・OBJ可視光モデルの読み込み
- Builderで生成した3DGS PLY、およびSPLAT・SPZの読み込み（Sparkによる異方性スプラット描画）
- 視線連動MPR
- Axial・Coronal・Sagittal固定MPR
- MPR画像の3D空間への重畳
- メッシュ前景のOIT半透明表示、3DGS前景のGaussian opacity制御
- CT値しきい値によるMPR背景の透過
- Window Level・Window Width調整
- 最近傍補間・三線形補間
- モデルの位置・回転・スケール調整
- 回転・平行移動・ズームと操作状態のロック

## 基本操作

- ドラッグ：3Dモデルを回転
- Shift＋ドラッグ：画面に沿って平行移動
- ホイール／トラックパッド：ズーム
- 鍵アイコン：現在の重畳状態を固定・解除
- `みかん`／`バナナ`／`MESH`／`GS`：デモデータを切り替え
- `For Specialist`：詳細設定を表示
- `For Specialist` → `データ読込`：手元のCT・モデルを選択
- 3DGSは `データ読込` → `3DGSモデル` から選択します。BuilderのCT拘束出力 `gaussian/splat.ply` はLPS/mmのまま読み込み、既存の位置・回転・スケール・不透明度設定とMPR連動を使用できます。写真のみの任意座標モデルはCTとの整合が別途必要です。
- GSに背景が含まれていても対象へ向けるよう、CT読込済みならカメラはCT範囲の中心を注視します。GSの座標は変えません。対応するCTを先に読み込んでください。
- 「位置合わせ詳細」のCT座標X/Y/Z反転・重畳U/V反転は、モデル種類によらず既定ですべてOFFです。モデル読込時と重畳UVリセット時もU/VをOFFにします。手動での反転は引き続き可能です。
- MPRの画像行と断面のV方向を内部で揃え、初回表示もGS経由の切替後も同じ上下方向に描画します。反転チェックで内部の画像転送方向を補正する必要はありません。
- 読み込むCTと可視光モデルは、同じ座標系へ高精度に整合されている必要があります。

## ローカル起動

GSボタンは `data/gs/` の `viewsync-bundle.json`・`model.ply.gz`・`ct.mha` を読み込みます。登録元はBuilderの `ViewSync-20261114-224725-5ff19ab3-9bbdb906` 出力です。GSはgzipをブラウザ内で展開し、元の `model.ply` として既存のBuilder一式読込へ渡します。画質・座標・manifest内の元PLYハッシュは変わりません。CTのaffineをmanifestと検証し、座標の手動補正をリセットしてDICOM LPS/mmのまま表示します。GS圧縮データ・MHA・manifest・QC・READMEはGit対象で、元の大きい `data/gs/model.ply` のみGit対象外です。GitHub Pagesにも同じファイルを配信します。元データと従来のMESHのファイル配置は変更しません。デモボタンはファイル選択を使わないため、ブラウザのフォルダ「アップロード」確認は出ません。手動フォルダ選択時の確認はブラウザ標準で、選択データはブラウザ内で処理し外部へ送信しません。

MacARのPythonライブ処理は[MacARの説明](MacAR/README.md)を参照してください。コードは`MacAR/`、ローカル画像・特徴地図・モデル・ログはGit対象外の`data/MacAR/`に分離しています。[データ配置](MacAR/docs/data-layout.md)。以下は独立したブラウザビューアの起動方法です。

Node.jsやビルド処理は不要です。

macOSでは、リポジトリ直下の `start_viewsync.command` をダブルクリックすると、ローカルサーバー（127.0.0.1:5173）を起動して既定のブラウザでViewSyncを開きます。Python 3が必要です。使用中は起動したターミナルを開いたままにし、Control＋Cで停止してください。すでに同じポートでViewSyncが動いている場合は画面だけを開き、既存サーバーは停止しません。別のアプリがポートを使用している場合は、エラーを表示して終了します。

```bash
git clone https://github.com/daisuke0315/UXbrowse.git
cd UXbrowse
python3 -m http.server 5173
```

- ブラウザで `http://localhost:5173/` を開きます。
- 最新版のChrome、Edge、Safariを推奨します。
- 大きなCTや3Dモデルでは、端末のメモリ容量やGPU性能により動作が重くなる場合があります。

## PSP連携モック

既存のデスクトップDICOMビューアをPSP風のモックとして利用し、表示中の検査にViewSyncデータがある場合だけ外部ブラウザで開けます。

```bash
tools/start_dicom_viewer.command /path/to/dicom-folder
```

検査の対応付けとデモ方法は[PSP Mock Viewerの説明](tools/README_psp_mock.md)を参照してください。

## 対応データ

- DICOM：単一フレームCT、非圧縮Little Endian、16-bit Pixel Data
- MHA：3次元、バイナリ、`ElementDataFile = LOCAL`
- 3Dモデル：GLB、OBJ、3DGS PLY（位置・スケール・回転・opacity・SH DC色を含む）、SPLAT、SPZ。通常の点群PLY・メッシュPLYは3DGSとして受け付けません。
- 3DGS描画はBuilderと同じSpark 2.1.0を同梱し、実行時にCDNから取得しません。座標の自動正規化・上下反転はしません。CT断面の手前を表示画素ごとに切断します。カメラへ投影したGaussian描画面での切断であり、物体の実断面形状を生成する処理ではありません。GSの幾何精度・CT整合精度は入力データに依存します。
- MHA ElementType：`MET_SHORT`、`MET_USHORT`、`MET_FLOAT`、`MET_CHAR`、`MET_UCHAR`、`MET_INT`、`MET_UINT`、`MET_DOUBLE`

## 未対応

- JPEG・JPEG-LS・JPEG 2000圧縮DICOM
- Enhanced CT
- `.mhd + .raw`
- PACS・DICOMweb接続
- 患者情報管理やデータ保存
- CTと可視光モデルの自動位置合わせ

## ディレクトリ

- `src/`：ビューア、MPR、座標変換、Three.js連携
- `vendor/`：ブラウザ実行に必要な外部ライブラリ
- `data/`：公開デモデータ
- `docs/`：設計・座標系・研究開発状況
- `tools/`：データ処理とデスクトップDICOMビューア
- `tests.html`：ブラウザ単体テスト

## 技術資料

- [ViewSync Builder：CT-GCP拘束フォトグラメトリ（開発中）](ViewSyncBuilder/README.md)
- [プロジェクト概要](docs/project-overview.md)
- [設計判断](docs/architecture-decisions.md)
- [研究・開発状況](docs/research-status.md)
- [座標系](docs/coordinate-system.md)
- [MPRアルゴリズム](docs/mpr-algorithm.md)
- [Three.js連動MPR](docs/dynamic-mpr.md)

## 注意事項

- 研究・技術検証段階のPoCです。
- 診断用途の医療機器ソフトウェアではありません。
- 臨床的な有用性、精度、安全性は今後の検証対象です。
- 公開デモには果物のデータのみを使用しています。
- ライセンスは現在未設定です。利用・改変・再配布を希望する場合は、事前にリポジトリ所有者へ確認してください。

## テスト

- `http://localhost:5173/tests.html` を開くと、座標変換・補間・MHA読込などの単体テストを実行できます。
- 単体テストは55件です（Builder一式の検証・MESH/GSの登録設定・gzip配信・重畳反転の既定値を含む）。
- `http://localhost:5173/gaussian-tests.html` は合成GS/CTによる実GPU試験32件、`gaussian-tests.html?normal-depth=1` は通常深度での同じ32件を実行します。PLY・SPLATの実復号、座標保持、MPR前後合成・透明背景・半透明・固定前側・距離フェード、CT中心への注視、モデル切替・再読込・遅延ロードの競合、初回とGS切替後のMPR上下方向・プレビューを確認します。
- Builder由来の実PLY（5,165 splatsおよび249,706 splats・約59MB）のUI読込・描画・回転・ズームを確認しました。SPZ実ファイル、継続描画FPS・長時間負荷、Safari実機、実CTとGSの物理的な一致精度は未検証です。


## Builder出力フォルダ（2026-11-14・現行仕様）
ファイルメニュー「DICOM / Builder出力フォルダ」でViewSync Builderの一式フォルダを選択できる。viewsync-bundle.jsonを検証し、ct.mhaと選択モデルを連続して開く。元DICOMはDICOM/に保持する。CTは選択モデル範囲へ1 voxelの余白付きで自動切り出しされる。画素値・spacing・方向を保持し、原点だけを元gridの切り出し位置へ移すため、モデルとDICOM LPS/mmで一致する。manifestのct.metadataは切り出し後、ct.source_metadataは実行時CT原本の情報、ct.cropは元gridでの切り出し範囲を表す。補間位置は切り出し後indexと元indexを記録し、実行時QCを同梱する。DICOM/は全シリーズの原本保管用で、表示には切り出し済みct.mhaを使う。3DGS PLY、Sparse/Dense点群PLY、メッシュPLY、テクスチャGLBを種類別に読み分ける。座標はすべてDICOM LPS/mm。手動の軸反転・移動・倍率は一式を開く際にリセットする。フォルダ内の相対参照だけを許可し、未対応schema、欠落ファイル、不正座標は読み込み前に拒否する。従来のDICOMフォルダ読込は継続する。

通常のBuilder GLBはY-up/mだが、一式出力のGLBには逆変換の親ノードが追加されLPS/mmになる。形状・テクスチャ・GS属性は再生成しない。Sparse/DenseのPLYは一式読込経由で点群として扱い、手動GSファイル入力は3DGS専用のまま。出力・読込の成功は精度保証ではなく、GS幾何精度や独立TRE未検証は未検証として扱う。

3DGSのMPR切断は表示画素ごとに判定し、更新時にGSを生成し直さない方式とする。中心単位で消す方式から移行し、境界のはみ出しと更新時のちらつきを改善する。実物の断面形状はCTを参照する。詳細：docs/dynamic-mpr.md。
