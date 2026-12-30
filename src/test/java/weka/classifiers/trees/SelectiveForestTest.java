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
 *    SelectiveForestTest.java
 *    Copyright (C) 2026 SelectiveForest contributors
 */

package weka.classifiers.trees;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import weka.classifiers.Classifier;
import weka.core.Attribute;
import weka.core.CheckGOE;
import weka.core.CheckOptionHandler;
import weka.core.DenseInstance;
import weka.core.Instances;
import weka.core.OptionHandler;
import weka.core.SerializationHelper;
import weka.core.Utils;

/**
 * Tests for SelectiveForest and SelectiveTree. They read the attributes of a
 * tree from its printed text, so they do not rely on the code that they check.
 */
class SelectiveForestTest {

  // ------------------------------------------------------------- the promise

  @ParameterizedTest
  @ValueSource(booleans = { true, false })
  void everyTreeSplitsOnAllRequiredAttributes(boolean yesNoClass)
    throws Exception {
    // numbers, categories, missing values and a name with a space
    Instances data = mixedData(yesNoClass);
    SelectiveForest forest = grow(data, 200, 1, "body weight, colour");
    for (Classifier tree : trees(forest)) {
      assertTrue(attributesIn(tree).containsAll(
        Arrays.asList("body weight", "colour")), tree.toString());
    }
    assertTrue(forest.treesGrown() > 200, "some trees must be discarded, "
      + "otherwise this test proves nothing");
    assertTrue(forest.toString().contains("discarded ones included: "
      + forest.treesGrown()));
  }

  @Test
  void aSingleTreeWorksToo() throws Exception {
    Instances data = numbers(200, 60);
    for (int seed = 1; seed <= 50; seed++) {
      SelectiveTree tree = new SelectiveTree();
      tree.setSeed(seed);
      tree.setRequiredAttributes("x1,x2");
      tree.buildClassifier(data);
      assertTrue(attributesIn(tree).containsAll(Arrays.asList("x1", "x2")));
      assertEquals(seed, tree.getSeed(), "training must not change settings");
    }
  }

  // --------------------------------------------------- nothing else is forced

  @ParameterizedTest
  @ValueSource(booleans = { true, false })
  void withoutRequiredAttributesItIsWekasOwnForest(boolean yesNoClass)
    throws Exception {
    Instances data = mixedData(yesNoClass);
    SelectiveForest forest = grow(data, 100, 1, "");
    assertArrayEquals(texts(normal(data, 100, 1)), texts(forest));
    assertEquals(100, forest.treesGrown());
  }

  @Test
  void treesThatHaveTheAttributesAnywayAreNotChanged() throws Exception {
    Instances data = numbers(200, 60);
    Classifier[] normal = trees(normal(data, 500, 1));
    Classifier[] kept = trees(grow(data, 500, 1, "x1,x2"));
    int same = 0;
    for (int i = 0; i < normal.length; i++) {
      if (attributesIn(normal[i]).containsAll(Arrays.asList("x1", "x2"))) {
        assertEquals(normal[i].toString(), kept[i].toString());
        same++;
      }
    }
    assertTrue(same > 50 && same < 450, "same: " + same);
  }

  /**
   * The simple way to get such a forest is to grow many normal trees and to
   * pick out the ones with the attributes. The result must look the same.
   */
  @Test
  void looksLikeNormalTreesPickedOutAfterwards() throws Exception {
    Instances data = numbers(200, 60);
    List<Classifier> normal = new ArrayList<>();
    List<Classifier> picked = new ArrayList<>();
    for (int seed = 100; picked.size() < 2000; seed++) {
      for (Classifier tree : trees(normal(data, 1000, seed))) {
        normal.add(tree);
        if (attributesIn(tree).containsAll(Arrays.asList("x1", "x2"))) {
          picked.add(tree);
        }
      }
    }
    List<Classifier> kept = Arrays.asList(trees(grow(data, 2000, 1, "x1,x2")));

    // about four times what chance can explain
    assertEquals(firstSplits(picked), firstSplits(kept), 0.05);
    assertEquals(splits(picked), splits(kept), 0.12);
    assertTrue(splits(normal) < splits(kept) - 0.5, "normal trees must "
      + "differ clearly, otherwise this test proves nothing");
  }

  @Test
  void anAttributeThatVariesInOnlyTwoRowsWorks() throws Exception {
    Instances data = numbers(40, 10);
    for (int i = 0; i < 40; i++) {
      data.instance(i).setValue(2, i < 2 ? 1 : 0); // x3
    }
    SelectiveForest forest = grow(data, 100, 1, "x3");
    for (Classifier tree : trees(forest)) {
      assertTrue(attributesIn(tree).contains("x3"));
    }
    assertArrayEquals(texts(forest), texts(grow(data, 100, 1, "x3")));
  }

  // --------------------------------------------------------- errors are shown

  @ParameterizedTest
  @CsvSource({ "1,typo", "4,typo", "1,X1", "4,class" })
  void aWrongNameIsReported(int threads, String name) {
    String message = errorOf(numbers(100, 10), threads, "x2," + name);
    assertTrue(message.contains("'" + name + "'"), message);
  }

  @ParameterizedTest
  @ValueSource(ints = { 1, 4 })
  void anImpossibleRequestIsReported(int threads) {
    Instances data = numbers(100, 10);
    for (int i = 0; i < data.numInstances(); i++) {
      data.instance(i).setValue(2, 7); // x3 is always 7: no split possible
    }
    String message = errorOf(data, threads, "x1,x3");
    assertTrue(message.contains("x1,x3") && message.contains("maxTries"),
      message);
  }

  // ----------------------------------------------------------- works in WEKA

  @Test
  void theNumberOfThreadsDoesNotMatter() throws Exception {
    Instances data = numbers(200, 60);
    SelectiveForest one = forest(100, 1, "x1,x2");
    SelectiveForest four = forest(100, 1, "x1,x2");
    four.setNumExecutionSlots(4);
    one.buildClassifier(data);
    four.buildClassifier(data);
    assertArrayEquals(texts(one), texts(four));
    assertEquals(one.treesGrown(), four.treesGrown());
  }

  @Test
  void optionsKeepTheirValues() throws Exception {
    SelectiveForest forest = new SelectiveForest();
    forest.setOptions(Utils.splitOptions("-I 50 -K 3 -S 5 -max-tries 77 "
      + "-required-attributes \"body weight,x2\" -attribute-importance"));
    assertEquals("body weight,x2", forest.getRequiredAttributes());
    assertEquals(77, forest.getMaxTries());
    assertEquals(50, forest.getNumIterations());
    assertEquals(3, forest.getNumFeatures());

    SelectiveForest copy = new SelectiveForest();
    copy.setOptions(forest.getOptions());
    assertArrayEquals(forest.getOptions(), copy.getOptions());
    assertEquals("body weight,x2", copy.getRequiredAttributes());
    assertEquals(77, copy.getMaxTries());
  }

  @Test
  void aSavedModelStaysTheSame() throws Exception {
    Instances data = mixedData(true);
    SelectiveForest forest = grow(data, 50, 1, "colour");
    ByteArrayOutputStream file = new ByteArrayOutputStream();
    SerializationHelper.write(file, forest);
    SelectiveForest loaded = (SelectiveForest) SerializationHelper.read(
      new ByteArrayInputStream(file.toByteArray()));
    for (int i = 0; i < data.numInstances(); i++) {
      assertArrayEquals(forest.distributionForInstance(data.instance(i)),
        loaded.distributionForInstance(data.instance(i)));
    }
    assertEquals(forest.toString(), loaded.toString());
  }

  @Test
  void importanceCountsOnlyTheTreesThatAreKept() throws Exception {
    Instances data = numbers(200, 30);
    SelectiveForest forest = forest(100, 1, "x1,x2");
    forest.setComputeAttributeImportance(true);
    forest.buildClassifier(data);
    double[] counts = new double[data.numAttributes()];
    forest.computeAverageImpurityDecreasePerAttribute(counts);

    double[] expected = new double[data.numAttributes()];
    for (Classifier tree : trees(forest)) {
      for (String name : attributesIn(tree)) {
        expected[data.attribute(name).index()] += 0.5; // two lines per split
      }
    }
    assertArrayEquals(expected, counts);

    // Without this setting, the counts must not take up memory
    for (Classifier tree : trees(grow(data, 10, 1, "x1,x2"))) {
      assertNull(((RandomTree) tree).getImpurityDecreases());
    }
  }

  @Test
  void passesWekasOwnChecksForSettings() {
    check(new SelectiveTree(), "-required-attributes", "x1,x2",
      "-max-tries", "5");
    check(new SelectiveForest(), "-required-attributes", "x1,x2", "-I", "20");
  }

  private static void check(OptionHandler scheme, String... options) {
    CheckOptionHandler optionCheck = new CheckOptionHandler();
    optionCheck.setSilent(true);
    optionCheck.setOptionHandler(scheme);
    optionCheck.setUserOptions(options);
    optionCheck.doTests();
    assertTrue(optionCheck.getSuccess(), "options of " + scheme.getClass());

    CheckGOE windowCheck = new CheckGOE(); // the window with the settings
    windowCheck.setSilent(true);
    windowCheck.setObject(scheme);
    windowCheck.doTests();
    assertTrue(windowCheck.getSuccess(), "window of " + scheme.getClass());
  }

  // ----------------------------------------------------------------- helpers

  /** These two let the tests look at the single trees. */
  static class OpenForest extends SelectiveForest {
    private static final long serialVersionUID = 1L;

    Classifier[] trees() {
      return m_Classifiers;
    }
  }

  static class OpenNormalForest extends RandomForest {
    private static final long serialVersionUID = 1L;

    Classifier[] trees() {
      return m_Classifiers;
    }
  }

  static Classifier[] trees(RandomForest forest) {
    return forest instanceof OpenForest ? ((OpenForest) forest).trees()
      : ((OpenNormalForest) forest).trees();
  }

  static String[] texts(RandomForest forest) {
    return Arrays.stream(trees(forest)).map(Object::toString)
      .toArray(String[]::new);
  }

  static SelectiveForest forest(int trees, int seed, String required) {
    SelectiveForest forest = new OpenForest();
    forest.setNumIterations(trees);
    forest.setSeed(seed);
    forest.setRequiredAttributes(required);
    return forest;
  }

  static SelectiveForest grow(Instances data, int trees, int seed,
    String required) throws Exception {
    SelectiveForest forest = forest(trees, seed, required);
    forest.buildClassifier(data);
    return forest;
  }

  static RandomForest normal(Instances data, int trees, int seed)
    throws Exception {
    RandomForest forest = new OpenNormalForest();
    forest.setNumIterations(trees);
    forest.setSeed(seed);
    forest.buildClassifier(data);
    return forest;
  }

  /** The error message that the user sees. */
  static String errorOf(Instances data, int threads, String required) {
    SelectiveForest forest = forest(8, 1, required);
    forest.setMaxTries(5);
    forest.setNumExecutionSlots(threads);
    PrintStream console = System.err;
    System.setErr(new PrintStream(new ByteArrayOutputStream()));
    try {
      return assertThrows(Exception.class, () -> forest.buildClassifier(data))
        .getMessage();
    } finally {
      System.setErr(console);
    }
  }

  /** A printed line of a tree looks like this: "|   |   x7 >= 0.31 : yes". */
  static final Pattern LINE = Pattern.compile(
    "(?m)^(?:\\|   )*(.+?) (?:<|>=|=) ");

  /** The attribute of each line, the first split first. */
  static List<String> attributesIn(Classifier tree) {
    List<String> names = new ArrayList<>();
    Matcher line = LINE.matcher(tree.toString());
    while (line.find()) {
      names.add(line.group(1));
    }
    return names;
  }

  /** Share of trees whose first split is on x1 or x2. */
  static double firstSplits(List<Classifier> trees) {
    return trees.stream().map(SelectiveForestTest::attributesIn)
      .filter(names -> !names.isEmpty())
      .filter(names -> names.get(0).equals("x1") || names.get(0).equals("x2"))
      .count() / (double) trees.size();
  }

  /** Average number of splits on x1 or x2 in one tree. */
  static double splits(List<Classifier> trees) {
    return trees.stream().flatMap(tree -> attributesIn(tree).stream())
      .filter(name -> name.equals("x1") || name.equals("x2")).count()
      / 2.0 / trees.size(); // two lines per split
  }

  /** Random numbers x1, x2, ... The class depends on the first five. */
  static Instances numbers(int rows, int attributes) {
    ArrayList<Attribute> list = new ArrayList<>();
    for (int j = 1; j <= attributes; j++) {
      list.add(new Attribute("x" + j));
    }
    list.add(new Attribute("class", Arrays.asList("no", "yes")));
    Instances data = new Instances("numbers", list, rows);
    data.setClassIndex(attributes);
    Random random = new Random(1);
    for (int i = 0; i < rows; i++) {
      double[] x = new double[attributes + 1];
      for (int j = 0; j < attributes; j++) {
        x[j] = random.nextGaussian();
      }
      double sum = 0.8 * x[0] + 0.8 * x[1] + x[2] + 0.8 * x[3] + 0.6 * x[4];
      x[attributes] = sum + random.nextGaussian() > 0 ? 1 : 0;
      data.add(new DenseInstance(1, x));
    }
    return data;
  }

  /** Numbers, categories and missing values. The class comes first. */
  static Instances mixedData(boolean yesNoClass) {
    ArrayList<Attribute> list = new ArrayList<>();
    list.add(yesNoClass ? new Attribute("ill", Arrays.asList("no", "yes"))
      : new Attribute("score"));
    list.add(new Attribute("body weight"));
    list.add(new Attribute("colour", Arrays.asList("red", "green", "blue")));
    for (int j = 1; j <= 30; j++) {
      list.add(new Attribute("noise" + j));
    }
    Instances data = new Instances("mixed", list, 150);
    data.setClassIndex(0);
    Random random = new Random(2);
    for (int i = 0; i < 150; i++) {
      double[] x = new double[list.size()];
      for (int j = 1; j < x.length; j++) {
        x[j] = j == 2 ? random.nextInt(3) : random.nextGaussian();
      }
      double score = x[1] + (x[2] == 0 ? 1.5 : 0) + random.nextGaussian();
      x[0] = !yesNoClass ? score : score > 0.5 ? 1 : 0;
      for (int j = 1; j < x.length; j++) {
        if (random.nextInt(20) == 0) {
          x[j] = Utils.missingValue();
        }
      }
      data.add(new DenseInstance(1, x));
    }
    return data;
  }
}
