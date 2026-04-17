"""
tf_setup.py — Add TensorFlow custom install path to sys.path
Import this at the start of any deep learning experiment if TF is in C:/tf_pkg
"""
import sys
import os

TF_PATH = "C:/tf_pkg"
if TF_PATH not in sys.path:
    sys.path.insert(0, TF_PATH)

# Suppress verbose TF logging
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
