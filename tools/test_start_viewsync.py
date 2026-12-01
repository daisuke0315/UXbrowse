"""Test the macOS launcher's observable behavior without opening a real browser."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class StartViewSyncTests(unittest.TestCase):
    def run_launcher(self, existing=False, server_fails=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "project with spaces"
            root.mkdir()
            launcher = root / "start_viewsync.command"
            shutil.copyfile(Path(__file__).resolve().parents[1] / launcher.name, launcher)
            commands = Path(temporary) / "bin"
            commands.mkdir()
            scripts = {
                "curl": '''#!/bin/sh
if [ "$TEST_EXISTING" = 1 ] || [ -f "$TEST_STATE/server" ]; then
  echo '<title>ViewSync</title>'
else
  exit 7
fi
''',
                "python3": '''#!/bin/sh
[ "$TEST_SERVER_FAILS" = 1 ] && exit 23
pwd > "$TEST_STATE/cwd"
printf '%s\\n' "$@" > "$TEST_STATE/args"
touch "$TEST_STATE/server"
trap 'exit 0' TERM INT
while [ ! -f "$TEST_STATE/opened" ]; do sleep 0.05; done
''',
                "open": '''#!/bin/sh
printf '%s\\n' "$@" > "$TEST_STATE/opened"
''',
            }
            for name, script in scripts.items():
                target = commands / name
                target.write_text(script)
                target.chmod(0o755)
            env = {**os.environ, "PATH": f"{commands}:/usr/bin:/bin",
                   "TEST_STATE": temporary, "TEST_EXISTING": str(int(existing)),
                   "TEST_SERVER_FAILS": str(int(server_fails))}
            result = subprocess.run(["/bin/zsh", str(launcher)], cwd="/", env=env,
                                    capture_output=True, text=True, timeout=10)
            artifacts = {name: (Path(temporary) / name).read_text()
                         for name in ["opened", "cwd", "args"]
                         if (Path(temporary) / name).exists()}
            return result, artifacts, str(root)

    def test_existing_viewsync_only_opens_browser(self):
        result, files, _ = self.run_launcher(existing=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(files["opened"].strip(), "http://127.0.0.1:5173/")
        self.assertNotIn("args", files)

    def test_starts_from_another_directory_with_spaces_in_project_path(self):
        result, files, root = self.run_launcher()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(Path(files["cwd"].strip()).resolve(), Path(root).resolve())
        self.assertEqual(files["opened"].strip(), "http://127.0.0.1:5173/")
        self.assertEqual(files["args"].splitlines(),
                         ["-m", "http.server", "5173", "--bind", "127.0.0.1"])

    def test_failed_server_does_not_open_browser(self):
        result, files, _ = self.run_launcher(server_fails=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("opened", files)
        self.assertIn("起動できませんでした", result.stdout)


if __name__ == "__main__":
    unittest.main()
