# 从项目目录运行。检查分卷完整后等待解压结束，再进入完整实验。
set -euo pipefail
while [ "$(find HW4/chunks -type f -name '?-??????????' | wc -l)" -lt 1564 ]; do sleep 20; done
cd HW4
cat chunks/[0-3]-?????????? | sha256sum > archive.sha256
while ! test -e Dataset/metadata.json || ! test -e Dataset/mapping.json || ! test -e Dataset/testdata.json; do sleep 10; done
cd ..
until python HW4/inspect_data.py >HW4/check.log 2>&1; do sleep 10; done
bash HW4/run.sh