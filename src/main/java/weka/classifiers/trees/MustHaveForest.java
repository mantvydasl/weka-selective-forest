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
 *    MustHaveForest.java
 *    Copyright (C) 2026 MustHaveForest contributors
 */

package weka.classifiers.trees;

import weka.classifiers.Classifier;
import weka.core.Instances;
import weka.gui.ProgrammaticProperty;

/**
 * A random forest that keeps only trees that split on every attribute in a
 * given list.
 * <p>
 * It is WEKA's own {@link RandomForest} with {@link MustHaveTree} instead of
 * {@link RandomTree}. All settings of RandomForest work as usual. Without
 * required attributes, the forest is the same as RandomForest.
 */
public class MustHaveForest extends RandomForest {

  private static final long serialVersionUID = 1L;

  public MustHaveForest() {
    MustHaveTree tree = new MustHaveTree();
    tree.setDoNotCheckCapabilities(true); // the forest checks the data itself
    super.setClassifier(tree);
  }

  @Override
  public String globalInfo() {
    return "Random forest that keeps only trees that split on every attribute "
      + "in a given list (mustHave). A tree without all of them is thrown away "
      + "and a new one is grown in its place. Nothing else is forced: where "
      + "and how often the required attributes are used is left to chance. "
      + "Without required attributes, this is the same as RandomForest.\n\n"
      + "For more information on random forests, see:\n\n"
      + getTechnicalInformation();
  }

  @Override
  protected String defaultClassifierString() {
    return MustHaveTree.class.getName();
  }

  @Override
  @ProgrammaticProperty
  public void setClassifier(Classifier newClassifier) {
    if (!(newClassifier instanceof MustHaveTree)) {
      throw new IllegalArgumentException(
        "MustHaveForest: Argument of setClassifier() must be a MustHaveTree.");
    }
    super.setClassifier(newClassifier);
  }

  @Override
  public void buildClassifier(Instances data) throws Exception {
    // When WEKA builds several trees at the same time, it does not pass on
    // the errors of single trees. So look for wrong names first, and make sure
    // afterwards that every tree has its attributes.
    MustHaveTree.findAttributes(getMustHave(), data);
    super.buildClassifier(data);
    for (Classifier tree : m_Classifiers) {
      ((MustHaveTree) tree).checkFound();
    }
  }

  /**
   * Number of trees grown for the current model, discarded ones included.
   *
   * @return the number of trees, or 0 without a model
   */
  public int treesGrown() {
    int sum = 0;
    if (m_Classifiers != null) {
      for (Classifier tree : m_Classifiers) {
        sum += ((MustHaveTree) tree).treesGrown();
      }
    }
    return sum;
  }

  @Override
  public String toString() {
    String text = super.toString().replaceFirst("RandomForest",
      "MustHaveForest");
    if (m_Classifiers == null || getMustHave().isEmpty()) {
      return text;
    }
    return text + "\n\nEvery tree splits on: " + getMustHave()
      + "\nTrees grown in total, discarded ones included: " + treesGrown()
      + "\n";
  }

  public String mustHaveTipText() {
    return tree().mustHaveTipText();
  }

  public String getMustHave() {
    return tree().getMustHave();
  }

  /**
   * Sets the attributes that every tree must split on.
   *
   * @param names attribute names, separated by commas
   */
  public void setMustHave(String names) {
    tree().setMustHave(names);
  }

  public String maxTriesTipText() {
    return tree().maxTriesTipText();
  }

  public int getMaxTries() {
    return tree().getMaxTries();
  }

  /**
   * Sets how many trees to grow for one place in the forest before giving up.
   *
   * @param maxTries at least 1
   */
  public void setMaxTries(int maxTries) {
    tree().setMaxTries(maxTries);
  }

  private MustHaveTree tree() {
    return (MustHaveTree) getClassifier();
  }

  public static void main(String[] args) {
    runClassifier(new MustHaveForest(), args);
  }
}
