#!/bin/bash
# Fully detached server launcher using double-fork technique
cd /home/z/my-project

# Remove old log
rm -f dev.log

# Double-fork: parent exits immediately, grandchild is orphaned to PID 1
nohup node node_modules/.bin/next start -p 3000 > dev.log 2>&1 &
PID=$!
disown $PID 2>/dev/null

# Wait briefly and report
sleep 3
if kill -0 $PID 2>/dev/null; then
  echo "SERVER_STARTED PID=$PID"
else
  echo "SERVER_FAILED"
fi
