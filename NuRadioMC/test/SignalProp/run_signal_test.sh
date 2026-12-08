set -e
cd NuRadioMC/test/SignalProp/
python3 T01test_python_vs_cpp.py
python3 T02test_analytic_D_T.py
python3 T04MooresBay.py
python3 T04MooresBay.py --python
python3 T05unit_test_C0.py
python3 T05unit_test_C0.py --python
python3 T09_compare_raytracing_modules.py
NUMBA_DISABLE_JIT=1 python3 T09_compare_raytracing_modules.py  # numba-compiled code is invisible to coverage
python3 T11test_find_solutions_known_geometries.py
python3 T12test_compare_cpp_python.py
python3 T12test_air_to_ice.py
NUMBA_DISABLE_JIT=1 python3 T12test_air_to_ice.py  # numba-compiled code is invisible to coverage
rm -r raytracing_output  # written by T09
python3 T12test_lazy_debug_logging.py
python3 test_set_medium.py

cd ../../examples/SignalProp
python3 example_3d.py
python3 A01IceCubePulserToARA.py
python3 ray_tracing_modules.py
python3 E02ToAir.py
rm -v example.png IceCubePulserToARA1.png IceCubePulserToARA2.png example_to_air.png
