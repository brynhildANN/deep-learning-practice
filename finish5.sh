set -e
until grep -q 'cross weights' expanded/HW5/infer.log 2>/dev/null; do sleep 15; done
python plots.py expanded >expanded/HW5/plots.log
python HW5/verify.py >expanded/HW5/verify.log
python HW5/official.py >expanded/HW5/official.log
echo verified