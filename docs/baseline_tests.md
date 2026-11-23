# Baseline Test Suite Status

Date: 2026-11-20
Platform: Windows, Python 3.11.9, pytest-9.1.1
Execution Command:
```powershell
cd "E:\CCTV Analytics"; $env:PYTHONPATH="E:\CCTV Analytics;E:\ANPR"; $env:ANPR_PATH="E:\ANPR"; .venv\Scripts\pytest.exe camera_analytics/tests --continue-on-collection-errors -q -rf
```

Total Status:
**18 failed, 760 passed, 1 skipped, 1 warning, 5 errors, 37 subtests passed**

---

## 1. Environment & Determinism Resolution
When executing with `PYTHONPATH="E:\CCTV Analytics;E:\ANPR"` and `ANPR_PATH="E:\ANPR"`:
- The package `anpr_v2` located at `E:\ANPR\anpr_v2` is imported cleanly.
- All vehicle LPR unit tests execute and **PASS**.
- The only test skipped is `camera_analytics/tests/test_vehicle_lpr_integration.py:33` because CUDA is not available on this CPU host.
- The two loitering slice2 tests in `test_zone_event_aggregator_slice2.py` now pass deterministically and have been removed from the failing list:
  ```
  camera_analytics/tests/test_zone_event_aggregator_slice2.py::test_loitering_plugin_enabled_time_based_threshold_and_by_zone PASSED [ 77%]
  camera_analytics/tests/test_zone_event_aggregator_slice2.py::test_loitering_plugin_disabled_parity PASSED [ 88%]
  ```
- Flaky test note: `camera_analytics/tests/test_pipeline_worker_bounded_retry.py` can occasionally fail when run as part of the full parallel suite due to thread timing/async scheduling jitter; it passes cleanly when run alone (e.g., 3/3 passed: 8 passed in 4.6s).

---

## 2. Collection Errors (5 files)
These 5 files fail during pytest collection due to missing external dependencies (`timm` for MiVOLO) or legacy unmigrated model imports:
1. `camera_analytics/tests/test_analytics_sdk.py` (`ImportError: cannot import name 'BoundingBox' from 'camera_analytics.models'`)
2. `camera_analytics/tests/test_analytics_validation_framework.py` (`ImportError: cannot import name 'Camera' from 'camera_analytics.models'`)
3. `camera_analytics/tests/test_entities.py` (`ImportError: cannot import name 'BoundingBox' from 'camera_analytics.models'`)
4. `camera_analytics/tests/test_mivolo_runtime_integration.py` (`ModuleNotFoundError: No module named 'timm'`)
5. `camera_analytics/tests/test_platform_abstraction.py` (`ModuleNotFoundError: No module named 'timm'`)

---

## 3. Skipped Tests (1 test)
1. `camera_analytics/tests/test_vehicle_lpr_integration.py:33` (`CUDA is not available`)

---

## 4. Failed Tests (18 tests)
These 18 failures are pre-existing in MiVOLO/TorchScript dependencies, zone engine legacy stubs, or mock infrastructure:
1. `camera_analytics/tests/test_ai_runtime_infrastructure.py::test_scheduler_and_multi_condition_triggers`
2. `camera_analytics/tests/test_ai_runtime_infrastructure.py::test_human_runtime_backwards_compatibility`
3. `camera_analytics/tests/test_engine_studio_live.py::test_human_runtime_coordinator_end_to_end`
4. `camera_analytics/tests/test_event_serialization_optimization.py::TestEventSerializationOptimization::test_log_publisher_with_detail_level`
5. `camera_analytics/tests/test_human_production_runtime.py::test_lock_manager_and_state_updater`
6. `camera_analytics/tests/test_human_production_runtime.py::test_mivolo_module_placeholder_lifecycle`
7. `camera_analytics/tests/test_human_production_runtime.py::test_scheduler_integration_and_metrics`
8. `camera_analytics/tests/test_human_representation.py::test_human_state_cache`
9. `camera_analytics/tests/test_mivolo_attribute_decoder.py::test_mivolo_attribute_decoder`
10. `camera_analytics/tests/test_mivolo_runtime.py::test_torchscript_backend_loading`
11. `camera_analytics/tests/test_mivolo_runtime.py::test_mivolo_post_processor`
12. `camera_analytics/tests/test_mivolo_runtime.py::test_real_mivolo_inference_and_scheduler`
13. `camera_analytics/tests/test_runtime_regression.py::TestRuntimeRegression::test_06_system_self_test_regression`
14. `camera_analytics/tests/test_studio_core.py::test_coordinator_and_snapshot_generation`
15. `camera_analytics/tests/test_zone_engine.py::TestZoneEngine::test_enter_event_single_fire`
16. `camera_analytics/tests/test_zone_engine.py::TestZoneEngine::test_exit_event_single_fire`
17. `camera_analytics/tests/test_zone_engine.py::TestZoneEngine::test_multi_zone_tracking`
18. `camera_analytics/tests/test_zone_engine.py::TestZoneEngine::test_stay_event_dwell_counting`

---

## 5. Pass Criterion
Zero new failures beyond the 18 listed above; zero new collection errors beyond the 5 listed above. Current official suite status: 18 failed, 760 passed, 1 skipped, 5 collection errors.
18 failed, 768 passed, 1 skipped, 5 errors, dengan Abandoned 35 dan retensi 4