set -e
mkdir -p expanded/HW5
cp HW5/{model.py,inference.py,raw.en,raw.zh,sp.model,sp.vocab} expanded/HW5/
sed '/^sp.SentencePieceTrainer.train/d' HW5/preprocess.py > expanded/HW5/preprocess.py
sed 's/\.0015\*min(step\/500,(500\//.00085*min(step\/1600,(1600\//' HW5/train.py > expanded/HW5/train.py
cd expanded
python -u HW5/preprocess.py 400726 >HW5/pre.log
cmp HW5/valid.json ../HW5/valid.json
cmp HW5/test.json ../HW5/test.json
python -u HW5/train.py trans 14 400726 T > HW5/T.log
python -u HW5/inference.py T > HW5/infer.log