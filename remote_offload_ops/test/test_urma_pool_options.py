"""直接编译 Pool 的实际参数解析代码，不依赖 URMA SDK。"""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class PoolOptionsTest(unittest.TestCase):
    def test_classify_timing_requires_csv(self):
        compiler = shutil.which("c++")
        if not compiler:
            self.skipTest("需要 C++17 编译器")
        root = Path(__file__).resolve().parent.parent
        pool = root/"test/urma_mock_pool"
        source = (pool/"urma_mock_pool.cpp").read_text()
        declarations = source[source.index("enum class PoolPattern"):source.index("uint16_t Bf16Pattern")]
        parser = source[source.index("bool ParseUint32"):source.index("void PrintHex")]
        includes = ('#include "host_offload/remote_du_session.h"\n'
                    '#include "test/urma_mock_pool/gather_kernels.h"\n'
                    '#include <cerrno>\n#include <cstdlib>\n#include <cstring>\n')
        main = "int main(int argc,char** argv) { Options options; return ParseOptions(argc,argv,&options) ? 0 : 2; }\n"
        with tempfile.TemporaryDirectory(prefix="pool-options-") as tmp:
            unit, binary = Path(tmp)/"options.cpp", Path(tmp)/"options"
            unit.write_text(includes+declarations+parser+main)
            subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                            "-pthread", "-I", str(root), str(unit), str(pool/"gather_kernels.cpp"),
                            "-o", str(binary)], check=True, timeout=60)
            for args, expected in (([], 0), (["--du-classify-timing"], 2),
                                   (["--du-overlap-csv", "trace.csv"], 0),
                                   (["--du-classify-timing", "--du-overlap-csv", "trace.csv"], 0),
                                   (["--du-overlap-csv", "trace.csv", "--du-classify-timing"], 0)):
                with self.subTest(args=args):
                    result = subprocess.run([str(binary), *args], capture_output=True, text=True, timeout=5)
                    self.assertEqual(result.returncode, expected, result.stderr)
                    if expected:
                        self.assertIn("--du-classify-timing requires --du-overlap-csv FILE", result.stderr)


if __name__ == "__main__":
    unittest.main()
