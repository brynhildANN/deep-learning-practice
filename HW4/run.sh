set -euo pipefail
python -u HW4/inspect_data.py | tee HW4/stats.log
python -u HW4/train.py 24 60 5 A > HW4/tiny.log
python -u HW4/inference.py tinyA | tee HW4/tiny.infer
python -u HW4/train.py 600 100000 24 ABCDEFG > HW4/train.log
tag=$(python -c "import json; print(max('ABCDEFG',key=lambda t:max(r['valacc'] for r in json.load(open('HW4/'+t+'.json')))))")
echo "$tag" > HW4/best.txt
python -u HW4/inference.py "$tag" | tee HW4/infer.log
python plots.py audio "$tag" | tee HW4/plots.log
python -u HW4/multicrop.py | tee HW4/multicrop.log
