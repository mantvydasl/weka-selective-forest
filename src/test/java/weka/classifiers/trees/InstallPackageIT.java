/*
 *   This program is free software: you can redistribute it and/or modify
 *   it under the terms of the GNU General Public License as published by
 *   the Free Software Foundation, either version 3 of the License, or
 *   (at your option) any later version.
 *
 *   This program is distributed in the hope that it will be useful,
 *   but WITHOUT ANY WARRANTY; without even the implied warranty of
 *   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *   GNU General Public License for more details.
 *
 *   You should have received a copy of the GNU General Public License
 *   along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

/*
 *    InstallPackageIT.java
 *    Copyright (C) 2026 SelectiveForest contributors
 */

package weka.classifiers.trees;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.stream.Collectors;

import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/**
 * Installs the finished zip file in an empty WEKA, as a user would do, and
 * trains a forest there. It runs in new Java programs that do not know the
 * classes of this project.
 */
class InstallPackageIT {

  @ParameterizedTest
  @CsvSource({ "en,US", "lt,LT" })
  void installAndUse(String language, String country, @TempDir Path folder)
    throws Exception {
    String[] java = { "-Duser.language=" + language, "-Duser.country="
      + country, "-DWEKA_HOME=" + folder.resolve("wekafiles") };
    run(java, "weka.core.WekaPackageManager", "-offline", "-install-package",
      new File(System.getProperty("package.zip")).getAbsolutePath());

    // weka.Run looks for the name in the same list as WEKA's windows
    String text = run(java, "weka.Run", ".SelectiveForest", "-t",
      writeData(folder), "-I", "20", "-required-attributes", "x1,x2");
    assertTrue(text.contains("Every tree splits on: x1,x2"), text);
    assertTrue(text.contains("Stratified cross-validation"), text);
  }

  private static String run(String[] javaOptions, String... command)
    throws IOException, InterruptedException {
    List<String> line = new ArrayList<>();
    line.add(new File(System.getProperty("java.home"), "bin/java").getPath());
    line.addAll(Arrays.asList(javaOptions));
    if (!System.getProperty("java.version").startsWith("1.")) {
      line.add("--add-opens=java.base/java.lang=ALL-UNNAMED"); // for WEKA
    }
    line.add("-cp");
    String here = new File("target").getAbsolutePath();
    line.add(Arrays.stream(System.getProperty("java.class.path").split(
      File.pathSeparator)).filter(path -> !new File(path).getAbsolutePath()
      .startsWith(here)).collect(Collectors.joining(File.pathSeparator)));
    line.addAll(Arrays.asList(command));

    File output = File.createTempFile("weka", ".txt");
    output.deleteOnExit();
    Process process = new ProcessBuilder(line).redirectErrorStream(true)
      .redirectOutput(output).start();
    process.getOutputStream().close(); // nobody is here to answer questions
    int exitCode = process.waitFor();
    String text = new String(Files.readAllBytes(output.toPath()),
      StandardCharsets.UTF_8);
    assertEquals(0, exitCode, text);
    return text;
  }

  private static String writeData(Path folder) throws IOException {
    StringBuilder text = new StringBuilder("@relation test\n");
    for (int j = 1; j <= 10; j++) {
      text.append("@attribute x").append(j).append(" numeric\n");
    }
    text.append("@attribute class {no,yes}\n@data\n");
    Random random = new Random(1);
    for (int i = 0; i < 100; i++) {
      double sum = 0;
      for (int j = 0; j < 10; j++) {
        double x = random.nextGaussian();
        sum += j < 3 ? x : 0;
        text.append(x).append(',');
      }
      text.append(sum > 0 ? "yes\n" : "no\n");
    }
    return Files.write(folder.resolve("data.arff"), text.toString().getBytes(
      StandardCharsets.UTF_8)).toString();
  }
}
