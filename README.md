# US Sector Strategy — 研究記録

[![CI](https://github.com/tsk-brc/us_sector_strategy/actions/workflows/ci.yml/badge.svg)](https://github.com/tsk-brc/us_sector_strategy/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**NYSE→TSE タイムゾーン・ラグを利用した日本業種 ETF 予測戦略の検証**

---

## 概要

本リポジトリは「米国セクター ETF の前日終値リターンから、翌営業日の日本業種 ETF リターンを予測できるか」という仮説を量的に検証した研究記録です。

**結論**: 技術検証としては成功。モデルは予測力（IC > 0）を示し、overnight 戦略は統計的有意性が認められる。しかし現時点では主力運用戦略として採用しない。日本業種 ETF の流動性制約・実行コスト・シグナル強度の不足が主な理由。

---

## 1. 最初の仮説

```
NYSE close (21:00 UTC = 翌 06:00 JST)
       ↓  8h の情報ラグ
TSE open (00:00 UTC = 09:00 JST)
```

NYSE は TSE が開く 3 時間前に閉まる。前日の米国業種別リターン（XLC, XLY, …, XLU の 11 銘柄）は、翌日の日本業種 ETF（1615.T〜1630.T の 15 銘柄）の open-to-close リターンを予測できるはずだ——という仮説を立てた。

**主要アライメント規則**: `align_signal_and_target()` は米国リターンを 1 日シフト（`us_returns.shift(1)`）してから JP カレンダーと inner-join する。行 `t` において「X = T−1 の米国終値リターン、y = T の日本 OC リターン」が成立する。

---

## 2. 実装した戦略群

| スクリプト | 目的 | 主要実装 |
|-----------|------|---------|
| `e2e_check.py` | 整合性検証・look-ahead bias 点検 | 5 日分アライメント表、展開窓 winsorize 修正 |
| `diagnose.py` | 損益分解・ボトルネック特定 | long/short 脚別 PnL、k 感度、モデル比較 |
| `turnover_study.py` | 回転率削減実験 | hold_days × buffer_zone × direction × model（64 設定） |
| `practical_assessment.py` | 空売り実行可能性評価 | ETF 流動性・スプレッド・借株コスト |
| `longonly_optimize.py` | long-only 最適化 | OC ターゲットでの long-only 全設定検証 |
| `cc_strategy.py` | CC ターゲット戦略 | overnight/OC/CC 分解、モデル×hold×方向 |
| `execution_realism.py` | 2 段階執行コスト分析 | Scenario A-D（CC上限/先物/ETF/2段階） |
| `overnight_strategy.py` | overnight 単独戦略評価 | コスト感度、タイミングルール（T0-T4） |
| `t3_practical.py` | T3 戦略実運用詳細評価 | Fixed/vol-adj、DD 分析、運用チェックリスト |

---

## 3. 検証で判明したこと

### 3-1. IC は正だが Sharpe が負（最初の壁）

OLS/Ridge/ElasticNet いずれも IC_mean ≈ +0.05（OC ターゲット）を達成したが、日次リバランスではコストが gross alpha を食い潰した。

```
Gross Sharpe : +2.83
Net Sharpe   : −0.17   ← コスト ~36%/yr（5bps × daily turnover）
```

回転率削減（hold_5d, buffer_zone）で Net Sharpe を +0.41 程度まで改善できたが、有意な alpha とは言えない水準にとどまった。

### 3-2. JP OC リターンには構造的な負ドリフトがある

日本業種 ETF の OC（open-to-close）リターンは全期間平均で **−14.0%/yr**。overnight gap の均値回帰が日中に起きるため、long-only OC 戦略は原理的に不利。最良の long-only OC 設定でも Net Sharpe **−2.31**。

### 3-3. リターンの構造：overnight が支配的

```
                 overnight   OC intraday   CC full-day
全期間平均(年率)   +24.6%      −14.0%        +10.6%
US シグナル相関    +0.662      −0.035        +0.458
IC (Spearman)    n/a (β)     +0.05         +0.15〜0.21
```

JP CC（close-to-close）リターンは overnight 成分が支配的で、US シグナルとの IC が OC の **3〜4 倍**に改善する。CC ターゲットに切り替えると ElasticNet|hold_5d|long_only で Net Sharpe **+0.46**（年率 +8.5%）まで改善した。

### 3-4. CC の見かけ上の改善は overnight beta に過ぎない

2 段階執行コスト分析で根本的な問題が判明した。

```
シナリオ                Net Sharpe  実行可能性
A: CC 上限（cc_strategy.py）  +0.46   ✗ 不可（JPクローズ時にUSシグナル未確定）
B: overnight EW（TOPIX先物）  +2.60   ✓ 可能だが pure beta（セクション選択なし）
C: OC セクター選択（ETF）     −2.27   ✗ コストで壊滅
D: 2段階合計（B + C）         +0.03   △ ほぼフラット
```

CC 戦略の alpha は overnight beta（TOPIX 等指数先物で代替可能）であり、US セクター信号に起因するセクター選択 alpha ではなかった。

---

## 4. 実運用不可と判断した理由

### 4-1. long-short・short-only：日本業種 ETF の空売り不可

NEXT FUNDS 業種 ETF（1615.T〜1630.T）の調査結果：

| 銘柄 | 1日売買代金 | 空売り可否 | 最小 RT スプレッド |
|------|-----------|----------|----------------|
| 1615.T（Banks） | ¥380M | 限定的 | **140bps**（¥143/株 × ¥1 刻み）|
| その他 14 銘柄 | <¥10M | **不可** | n/a |

保守的コスト（スプレッド 20bps + スリッページ 10bps + 借株 3%/yr）を適用すると、short-only 戦略は Net Sharpe **−0.28** となり採用不可。

### 4-2. long-only OC：構造的マイナスドリフト

前述の通り、JP OC リターンは −14%/yr の負ドリフトを持つため、long-only OC 戦略は原理的に不利。

### 4-3. CC ターゲット：2 段階執行の現実

CC を実取引で得るには「JP クローズで先物エントリー → JP オープンで業種 ETF に乗り換え」という 2 段階執行が必要。TOPIX mini 先物（overnight beta）は取れるが、overnight のセクター選択シグナルは JP クローズ時点では未確定。結果として OC 成分にのみセクター選択が効くが、OC の IC は ≈0.05 と弱く、ETF コスト 30bps/RT を超えられない（Net Sharpe ≈ 0）。

---

## 5. T3 戦略の最終評価

**T3: 前日 JP が正の日のみ overnight を TOPIX mini 先物で保有**

```
指標              T3 fixed    TOPIX 買い持ち
年率リターン        +6.91%       +12.32%
年率ボラ            8.84%        17.38%
Sharpe             +0.781        +0.709
最大 DD            −14.7%        −35.1%
alpha vs TOPIX    +3.86%/yr       —
beta vs TOPIX      0.25           1.00
保有時間比率        49.5%         100%
```

**年間コスト（TOPIX mini、1ロット前提）**
- RT スプレッド + スリッページ: 1.5bps × 年間 ≈ 120 trades ÷ 1yr = **1.87%/yr**
- 四半期ロール（4 回）: **0.06%/yr**
- 合計: **≈ 2.0%/yr**（+ 証拠金機会費用 0.5〜1.0%）

**評価**

| 観点 | 判定 |
|------|------|
| Sharpe が買い持ち (0.71) を上回る | ✓ |
| 最大 DD が 1/2.4 と浅い | ✓ |
| シグナルの統計的有意性（hold vs flat 差: p=0.30） | ✗ 弱い |
| 年率リターンが買い持ちを下回る (+6.9% vs +12.3%) | ✗ |
| 純粋 alpha ではなく低β TOPIX beta | △ |
| Vol-adj サイズ調整は fixed より悪化 | ✗ |
| 最小実用規模 ¥30M（1ロット証拠金比率 ~4%） | 制約あり |

**結論**: T3 は「TOPIX beta を半分の時間・ボラ比で保有する低β効率化戦略」として機能する。単独の主力戦略ではなく、**資金効率を高めるために他戦略と組み合わせるサテライト的位置づけ**に向いている。5年サンプルではシグナルの有意性が不足しており、単独採用の根拠には乏しい。

---

## 6. 今後の候補

優先度高い順：

1. **特徴量拡充による OC IC 改善**
   - USD/JPY 前日変化（FX 感応度）
   - VIX（リスクオン/オフ）
   - UST 金利（短期・長期スプレッド）
   - 業種固有因子（出来高モメンタム、RS）
   - 目標: OC IC を 0.05 → 0.15 以上。達成すれば ETF コスト 30bps/RT を吸収できる

2. **業種別 overnight シグナルの開発**
   - 現在の US→JP overnight 予測は "等ウェイト方向"（先物で捕捉）のみ
   - セクター別 overnight リターンの cross-sectional 予測 IC ≈ 0.15〜0.20（セクター EW overnight の t=4.7 から示唆）
   - 実行手段：OSE の業種先物（日経業種指数先物）が整備されれば実現可能

3. **より長期のサンプル検証**
   - 2019〜2023 の 5 年間には COVID ショック・金利急騰など特殊イベントが集中
   - 2010〜2018 年のデータで out-of-sample 検証が必要
   - 特に overnight ドリフトの持続性（structural break リスク）の確認

4. **代替ユニバース**
   - 大型流動性 ETF（TOPIX 17 業種 ETF や iShares MSCI Japan Sector など）への変更で空売りコストが改善する可能性
   - 個別株ユニバースへの拡張（流動性・借株の選別が可能）

---

## 7. 研究を再開するなら追加検証すべきこと

### 必須（再開前に実施）

- [ ] **FX・VIX 特徴量の追加**: `features/builder.py` に USD/JPY 日次変化、VIX 終値を追加し OC IC への寄与を測定
- [ ] **2010〜2018 アウトオブサンプル検証**: overnight ドリフトとシグナル IC が 2019〜2023 以前にも持続していたか確認
- [ ] **T3 シグナル有意性の bootstrapping**: hold vs flat の差を block bootstrap（ブロック長 21 日）で再検定。p < 0.05 が出なければ T3 を破棄

### 有用（時間があれば）

- [ ] **Sector-aware overnight model**: 前日の US セクター別リターンが JP overnight の cross-section を予測するか（OC では IC=0.05 だが overnight では？）
- [ ] **取引時間の最適化**: JP 前場 30 分 vs. 後場クローズ vs. 夜間セッション別の overnight return distribution 分析
- [ ] **他通貨圏への応用**: 欧州（DAX/CAC セクター → 翌日 JP）や ASX へのラグ検証

### 実装上の改善

- [ ] **データ範囲の拡張**: `START, END` を `2010-01-01`, `2024-12-31` に拡張（yfinance の履歴確認が必要）
- [ ] **ライブ信号の自動化**: TOPIX 終値取得 → T3 シグナル判定 → 発注メモ生成の日次スクリプト
- [ ] **ポートフォリオレベルのシミュレーション**: ¥単位での PnL、証拠金追跡、ロール日程管理

---

## アーキテクチャ概要

```
src/us_sector_strategy/
├── data/
│   ├── fetcher.py      # yfinance ダウンロード、US/JP ETF ユニバース定義
│   └── loader.py       # parquet キャッシュ（data/raw/）
├── preprocessing/
│   └── cleaner.py      # compute_close_returns, compute_open_to_close_returns,
│                       # align_signal_and_target（T→T+1 シフト処理）
├── features/
│   └── builder.py      # ラグ特徴量、rolling z-score、expanding winsorize
├── backtest/
│   ├── engine.py       # walk_forward_backtest（expanding window、63日再学習）
│   └── position_rules.py  # hold_days_positions, buffer_zone_positions,
│                           # apply_direction_filter
└── evaluation/
    └── metrics.py      # sharpe_ratio, max_drawdown, IC, strategy_report
```

**データフロー**:
```
fetcher → cleaner.align_signal_and_target
            ↓
        features.build_feature_matrix
            ↓
        backtest.walk_forward_backtest
            ↓
        position_rules.{hold_days / buffer_zone / direction_filter}
            ↓
        evaluation.strategy_report → results/*.csv
```

---

## 開発環境

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                          # テスト実行
ruff check src/ tests/          # lint
python scripts/t3_practical.py  # T3 戦略詳細評価（最終成果物）
```

- Python 3.8 以上、pandas 1.5〜2.0、scikit-learn 1.1〜1.3
- データは `data/raw/*.parquet` にキャッシュ（git 管理外）
- TOPIX データは `data/raw/topix_2019_2023.parquet`（1306.T 使用）

---

## 注意事項

- 本リポジトリは研究・教育目的のバックテスト記録です
- 投資助言や売買推奨ではありません
- 過去のパフォーマンスは将来の結果を保証しません
- 実運用への適用は自己責任で行ってください

## ライセンス

MIT License — 詳細は [LICENSE](LICENSE) を参照してください。
