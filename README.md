# astralis

天の川写真向けの星検出とスタック合成を行うRustワークスペースです。

## セットアップ

```bash
cargo build
```

## Star Detection

1枚の画像から星を検出し、マーカー付き画像を出力します。

実行例:

```bash
cargo run -p star-detection -- testdata/aaa.jpg tmp/aaa.jpg --max-dimension 1536
```

主なオプション:

- --max-dimension: 検出用に縮小する最大辺。大きい画像の高速化に有効。
- --threshold: 検出感度。小さいほど多く検出。
- --min-distance: 近接する検出点の間引き距離。

makeターゲット:

```bash
make sd_test
```

## Ground Detection

1枚の画像から地面領域マスクを検出します。

実行例:

```bash
cargo run -p detection-ground -- testdata/aaa.jpg tmp/ground-mask-aaa.png
```

makeターゲット:

```bash
make dg_test
make ground_mask_test
```

## Star Stack

複数画像を星位置で位置合わせし、合成画像を出力します。

実行例 (推奨: sigma clip + median基準):

```bash
cargo run -p star-stack -- testdata tmp/stacked-testdata.jpg --max-dimension 1536 --max-images 5 --stack-mode sigma-clip --reference-mode median
```

実行例 (平均合成 + median基準):

```bash
cargo run -p star-stack -- testdata tmp/stacked-testdata-average-median.jpg --max-dimension 1024 --max-images 3 --stack-mode average --reference-mode median
```

実行例 (星スタック + 地面スタック + 合成):

```bash
cargo run -p star-stack -- testdata tmp/stacked-composite.jpg --max-dimension 1024 --max-images 3 --stack-mode sigma-clip --ground-stack-mode mean --reference-mode median --save-ground-mask tmp/ground-mask.png
```

主なオプション:

- --stack-mode: 合成方式を選択。
	- average: 単純平均
	- sigma-clip: 画素単位シグマクリップ平均
	- mean: フレームスコア上下トリム後の平均
	- median: フレームスコア中央帯の平均（近似median）
	- max: 最大値合成
	- percentile: mean と max の混合
	- sigma-clip-mean: フレームスコアのシグマクリップ平均
	- weighted-mean: スコア重み付き平均
- --reference-mode: 基準フレームを選択。
	- first: 先頭フレーム
	- median: 中央フレーム
- --ground-stack-mode: 地面スタック方式を選択（stack-modeと同じ候補）。
- --ground-feather: 空/地面の合成境界フェザー半径。
- --save-ground-mask: 地面マスクの保存先（任意）。
- --sigma-clip-k: シグマクリップの閾値係数。
- --sigma-clip-iters: シグマクリップ反復回数。
- --trim-ratio: mean/percentile用の上下トリム率。
- --middle-ratio: median近似で使う中央帯の幅率。
- --percentile-p: percentile混合の係数算出に使うp値。
- --sigma-score-k: sigma-clip-mean用のスコア閾値係数。
- --weight-beta: weighted-meanのスコア偏差重み係数。
- --weight-gamma: weighted-meanのstar指標重み係数。
- --max-images: 合成に使う最大枚数。

makeターゲット:

```bash
make ss_test
make ss_composite_test
```