# 单独复制训练入口。对 C 组仅改变最大学习率，保持 24 轮的调度与随机种子。
set -eu
sed -e 's/lr=\.002,/lr=.0005,/' -e "s/else '')+tag/else 'low')+tag/" HW4/train.py >HW4/lr_trial.py
grep -q "else 'low'" HW4/lr_trial.py
python -u HW4/lr_trial.py 600 100000 24 C > HW4/lowC.log