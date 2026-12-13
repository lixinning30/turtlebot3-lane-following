# Sourced by the training and driving entry points.
if [[ -n ${ROBOTPART2_PYTHON:-} ]]; then
    project_python=$ROBOTPART2_PYTHON
elif [[ -x .venv/bin/python ]]; then
    project_python=.venv/bin/python
else
    project_python=python3
fi
