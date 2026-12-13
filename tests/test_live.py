from types import SimpleNamespace

import main
import simulation


def test_live_training_keeps_one_window_across_generations(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame
    from render import Renderer

    monkeypatch.setattr(main, "SAVED", tmp_path)
    monkeypatch.setattr(main, "LOGS", tmp_path)
    monkeypatch.setattr(main, "plot_run", lambda *args: None)
    monkeypatch.setattr(simulation, "MAX_STEPS", 10)
    seen, messages = set(), []

    class Window(Renderer):
        def draw(self, cave, pop, hud):
            seen.add(hud["gen"])
            return super().draw(cave, pop, hud)

        def status(self, message):
            super().status(message)
            messages.append(message)
            if "Esc to close" in message:
                pygame.event.post(pygame.event.Event(pygame.QUIT))

    monkeypatch.setattr(main, "make_renderer", Window)
    main.train_phase1(SimpleNamespace(seed=200, cave=None, run_seed=1,
                                      generations=3, render_every=2))
    assert seen == {0, 2}
    assert "Training generation 1" in messages[0]
    assert "Generation limit reached" in messages[-1]
    assert not pygame.display.get_init()


def test_recording_finalizes_mp4(tmp_path, monkeypatch):
    import shutil
    import subprocess
    import pytest
    import record

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Video tools unavailable")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(simulation, "MAX_STEPS", 4)
    output = tmp_path / "clip.mp4"
    args = SimpleNamespace(seed=2001, run_seed=0, generations=2, output=output, stride=2)
    record.record(args)
    frames = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(output)
    ])
    assert int(frames) > 80
    with pytest.raises(FileExistsError):
        record.record(args)


def test_fog_and_minimap_toggle_independently(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    import pygame
    from render import Renderer, BG
    from dashboard import PANEL
    from population import Population

    cave = main.make_cave(2001)
    pop = Population(2, cave)
    renderer = Renderer()
    try:
        camera = (950, 118)
        point = tuple(map(int, cave.centerline[100]))
        assert 300 < point[0] < 900 and 90 < point[1] < 730
        renderer.draw(cave, pop)
        assert renderer.screen.get_at(point)[:3] == BG
        assert renderer.screen.get_at(camera)[:3] == PANEL
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_g))
        renderer.draw(cave, pop)
        assert renderer.screen.get_at(point) == renderer.background.get_at(point)
        assert renderer.screen.get_at(camera)[:3] == PANEL
        for key in (pygame.K_g, pygame.K_m):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
        pop.x[1], pop.y[1] = point
        renderer.draw(cave, pop)
        assert renderer.screen.get_at(camera)[:3] == BG
        assert renderer.screen.get_at((point[0], point[1]+38))[:3] != BG
        pop.alive[1] = False
        renderer.draw(cave, pop)
        assert renderer.screen.get_at(point)[:3] == BG
    finally:
        renderer.close()
