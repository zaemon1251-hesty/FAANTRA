# EC2操作ルール

## EC2インスタンス終了前の必須チェックリスト

EC2インスタンスをterminateする前に、以下を**必ず**確認・実行すること。

### ダウンロード必須ファイル

1. **チェックポイント**: `~/faantra/save/` 以下の `best_checkpoint.ckpt`
2. **トレーニングログ**: 実験名に対応するログファイル
   - ログファイル名は実験によって異なる（`training.log`, `exp1_training.log`, `exp2_training.log` など）
   - `ls ~/faantra/*.log` で実際のファイル名を確認してからダウンロードする
   - ログがないとベストエポック・mAP推移が一切わからなくなる

### 確認コマンド

```bash
# ログファイル一覧を確認
ssh -i ~/.ssh/faantra-training-key.pem ubuntu@$EC2_IP "ls ~/faantra/*.log"

# saveディレクトリ構造を確認
ssh -i ~/.ssh/faantra-training-key.pem ubuntu@$EC2_IP "find ~/faantra/save -name 'best_checkpoint.ckpt'"
```

## 教訓（2026-04-07）

Exp1bの学習完了後、`download_and_terminate.sh` が `training.log` を探したが、
実際のログは `exp1_training.log` という名前だったためダウンロードに失敗した。
その結果、ベストエポックがepoch 11かどうか最終的に確認できなくなった。
