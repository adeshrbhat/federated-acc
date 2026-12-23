from dashboard.lab import Training, network, road


def test_lab_modes():
    assert network().count('class="signal"') == 10
    assert 'class="signal"' not in network(motion=False)
    run = Training(2)
    assert run.update("ROUND 1/2")
    assert run.update("[Client 01/2] loading local data and training...")
    assert network(run).count('class="signal"') == 1
    assert 'class="signal"' not in network(run, "Failed")
    assert run.update("[Client 01] examples=100 loss=2 MAE=1 RMSE=2")
    assert run.done == 1 and run.active == 0
    assert run.update("[GLOBAL TEST] Round 1: MAE=1 RMSE=2 R2=0.8")
    assert "R² 0.8" in network(run)
    assert run.update("ROUND 2/2") and run.done == 0
    assert "Round 1:" in network(run)
    assert 'class="signal"' not in network(run, "Completed")


def test_forecast_can_disable_motion():
    assert 'class="lead"' in road(15, 18, True)
    assert 'class="lead"' not in road(15, 18, False)
