"""SourceAFIS (Java, Apache-2.0) minutiae matcher through JPype.

Requirements (neither is a project dependency):
  * Java 11 or newer on PATH or in JAVA_HOME (tested with Amazon Corretto 21);
  * the `jpype1` Python package: run with `uv run --with jpype1 ...`;
  * SourceAFIS 3.18.1 and its runtime dependencies from Maven Central in
    MODELS_DIR/sourceafis-3.18.1/*.jar (`download_jars()` fetches them and checks the
    Maven SHA-1 of every file).

Input: the colour crop goes through `preprocess.preprocess` (grey, CLAHE, ridges dark,
500 ppi, white background); the template is built at dpi=500. The score is SourceAFIS's
similarity score (higher = more similar). SourceAFIS documents a score of 40 as
corresponding to FMR = 0.01 %; that is used for `decision` only. The study's
thresholds come from impostor scores (metrics.fnmr_at_fmr).
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path

import numpy as np

from mehndiprint.match.preprocess import TARGET_PPI, preprocess
from mehndiprint.paths import MODELS_DIR

VERSION = "3.18.1"
JAR_DIR = MODELS_DIR / f"sourceafis-{VERSION}"
DEFAULT_THRESHOLD = 40.0
MIN_JAVA = 11
MAVEN = "https://repo1.maven.org/maven2"

# Runtime (compile-scope) closure of com.machinezoo.sourceafis:sourceafis:3.18.1, read from the POMs.
ARTIFACTS = [
    ("com.machinezoo.sourceafis", "sourceafis", VERSION),
    ("com.machinezoo.stagean", "stagean", "1.3.0"),
    ("com.machinezoo.closeablescope", "closeablescope", "1.0.1"),
    ("com.machinezoo.noexception", "noexception", "1.9.1"),
    ("org.slf4j", "slf4j-api", "2.0.9"),
    ("com.machinezoo.fingerprintio", "fingerprintio", "1.3.1"),
    ("it.unimi.dsi", "fastutil", "8.5.12"),
    ("commons-io", "commons-io", "2.15.0"),
    ("com.google.code.gson", "gson", "2.10.1"),
    ("com.fasterxml.jackson.core", "jackson-databind", "2.15.3"),
    ("com.fasterxml.jackson.core", "jackson-core", "2.15.3"),
    ("com.fasterxml.jackson.core", "jackson-annotations", "2.15.3"),
    ("com.fasterxml.jackson.dataformat", "jackson-dataformat-cbor", "2.15.3"),
    ("com.github.mhshams", "jnbis", "2.1.2"),
]


class SourceAFISUnavailable(RuntimeError):
    """Java, JPype or the SourceAFIS jars are missing."""


def java_version() -> int | None:
    """Major version of the `java` on JAVA_HOME or PATH, or None."""
    home = os.environ.get("JAVA_HOME")
    exe = str(Path(home) / "bin" / "java") if home else shutil.which("java")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r'version "(\d+)(?:\.(\d+))?', out.stderr + out.stdout)
    if not m:
        return None
    major = int(m.group(1))
    return int(m.group(2)) if major == 1 and m.group(2) else major  # "1.8" -> 8


def download_jars(jar_dir: Path = JAR_DIR) -> list[Path]:
    """Fetch the jars from Maven Central into `jar_dir`, verifying each file's SHA-1."""
    jar_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for g, a, v in ARTIFACTS:
        url = f"{MAVEN}/{g.replace('.', '/')}/{a}/{v}/{a}-{v}.jar"
        dst = jar_dir / f"{a}-{v}.jar"
        want = urllib.request.urlopen(url + ".sha1", timeout=60).read().decode()[:40]
        if not dst.exists() or hashlib.sha1(dst.read_bytes()).hexdigest() != want:
            data = urllib.request.urlopen(url, timeout=300).read()
            if hashlib.sha1(data).hexdigest() != want:
                raise SourceAFISUnavailable(f"SHA-1 mismatch for {url}")
            dst.write_bytes(data)
        out.append(dst)
    return out


def jars(jar_dir: Path = JAR_DIR) -> list[Path]:
    found = sorted(Path(jar_dir).glob("*.jar"))
    names = {p.name for p in found}
    missing = [f"{a}-{v}.jar" for _, a, v in ARTIFACTS if f"{a}-{v}.jar" not in names]
    if missing:
        raise SourceAFISUnavailable(f"missing jars in {jar_dir}: {missing} (run sourceafis.download_jars())")
    return found


def available(jar_dir: Path = JAR_DIR) -> tuple[bool, str]:
    jv = java_version()
    if jv is None or jv < MIN_JAVA:
        return False, f"Java {MIN_JAVA}+ not found (found: {jv})"
    try:
        import jpype  # noqa: F401
    except ImportError:
        return False, "jpype1 is not installed (run with `uv run --with jpype1 ...`)"
    try:
        jars(jar_dir)
    except SourceAFISUnavailable as e:
        return False, str(e)
    return True, ""


def _start_jvm(jar_dir: Path):
    ok, why = available(jar_dir)
    if not ok:
        raise SourceAFISUnavailable(why)
    import jpype
    import jpype.imports  # noqa: F401  (enables `from com.machinezoo ... import`)

    if not jpype.isJVMStarted():
        jpype.startJVM(classpath=[str(p) for p in jars(jar_dir)], convertStrings=False)
    try:
        from com.machinezoo.sourceafis import (FingerprintCompatibility, FingerprintImage,
                                               FingerprintImageOptions, FingerprintMatcher,
                                               FingerprintTemplate)
    except ImportError as e:
        raise SourceAFISUnavailable(
            "the JVM was started earlier without the SourceAFIS jars on its classpath") from e
    return jpype, FingerprintCompatibility, FingerprintImage, FingerprintImageOptions, FingerprintMatcher, FingerprintTemplate


class SourceAFISMatcher:
    name = "sourceafis"

    def __init__(self, jar_dir: Path = JAR_DIR, dpi: float = TARGET_PPI, threshold: float = DEFAULT_THRESHOLD,
                 **preprocess_kwargs):
        (self._jpype, compat, self._Image, self._Options,
         self._Matcher, self._Template) = _start_jvm(Path(jar_dir))
        self.dpi, self.threshold = float(dpi), float(threshold)
        self.preprocess_kwargs = preprocess_kwargs
        self.provenance = {"sourceafis": str(compat.version()), "java": java_version(), "dpi": self.dpi,
                           "threshold": self.threshold, **{f"pre_{k}": v for k, v in preprocess_kwargs.items()}}

    def matcher_input(self, img_bgr: np.ndarray, px_per_mm: float | None = None) -> np.ndarray:
        return preprocess(img_bgr, px_per_mm, target_ppi=self.dpi, **self.preprocess_kwargs)

    def template(self, img_bgr: np.ndarray, px_per_mm: float | None = None):
        g = np.ascontiguousarray(self.matcher_input(img_bgr, px_per_mm))
        jp = self._jpype
        pixels = jp.JArray(jp.JByte)(g.view(np.int8).ravel())
        image = self._Image(int(g.shape[1]), int(g.shape[0]), pixels, self._Options().dpi(self.dpi))
        return self._Template(image)

    def compare(self, probe, ref) -> dict:
        s = float(self._Matcher(probe).match(ref))
        return {"score": s, "decision": s >= self.threshold}

    match = compare

    def compare_many(self, probe, refs: list) -> dict:
        m = self._Matcher(probe)  # index the probe once
        scores = [float(m.match(r)) for r in refs]
        best = int(np.argmax(scores))
        return {"score": scores[best], "decision": scores[best] >= self.threshold,
                "best_index": best, "n_refs": len(refs)}
