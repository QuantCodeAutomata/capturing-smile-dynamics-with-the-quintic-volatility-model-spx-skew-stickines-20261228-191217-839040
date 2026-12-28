#!/usr/bin/env bash
# Runs the test suite and every experiment from the repository root.
set -u
python -m pytest
for e in exp1_quantization exp2_term_structure exp3_empirical_ssr exp4_joint_spx_vix \
         exp5_joint_spx_vix_ssr exp6_same_smile_ssr exp7_stylized_facts exp8_zumbach; do
    python -m exp."$e" || exit 1
done
