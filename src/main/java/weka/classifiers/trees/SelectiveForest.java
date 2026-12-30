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
 *    SelectiveForest.java
 *    Copyright (C) 2026 SelectiveForest contributors
 */

package weka.classifiers.trees;

import weka.classifiers.Classifier;
import weka.core.Instances;
import weka.gui.ProgrammaticProperty;

/**
 * A random forest that keeps only trees that split on every attribute in a
 * given list.
 * <p>
 * It is WEKA's own {@link RandomForest} with {@link SelectiveTree} instead of
 * {@link RandomTree}. All settings of RandomForest work as usual. Without
 * required attributes, the forest is the same as RandomForest.
 */
public class SelectiveForest extends RandomForest {

  private static final long serialVersionUID = 1L;

  public SelectiveForest() {
    SelectiveTree tree = new SelectiveTree();
    tree.setDoNotCheckCapabilities(true); // the forest checks the data itself
    super.setClassifier(tree);
  }

  @Override
  public String globalInfo() {
    return "Random forest that keeps only trees that split on every attribute "
      + "in a given list (requiredAttributes). A tree without all of them is "
      + "thrown away and a new one is grown in its place. Nothing else is "
      + "forced: where and how often the required attributes are used is left "
      + "to chance. Without required attributes, this is the same as "
      + "RandomForest.\n\n"
      + "For more information on random forests, see:\n\n"
      + getTechnicalInformation();
  }

  @Override
  protected String defaultClassifierString() {
    return SelectiveTree.class.getName();
  }

  @Override
  @ProgrammaticProperty
  public void setClassifier(Classifier newClassifier) {
    if (!(newClassifier instanceof SelectiveTree)) {
      throw new IllegalArgumentException("SelectiveForest: Argument of "
        + "setClassifier() must be a SelectiveTree.");
    }
    super.setClassifier(newClassifier);
  }

  @Override
  public void buildClassifier(Instances data) throws Exception {
    // When WEKA builds several trees at the same time, it does not pass on
    // the errors of single trees. So look for wrong names first, and make sure
    // afterwards that every tree has its attributes.
    SelectiveTree.findAttributes(getRequiredAttributes(), data);
    super.buildClassifier(data);
    for (Classifier tree : m_Classifiers) {
      ((SelectiveTree) tree).checkFound();
    }
  }

  @Override
  protected Instances getTrainingSet(int iteration) throws Exception {
    int[] number = { 0 };
    ((SelectiveTree) m_Classifiers[iteration]).m_NewSample =
      () -> sample(iteration, ++number[0]);
    return sample(iteration, 0);
  }

  /** Takes a random sample of the rows. Number 0 is WEKA's normal sample. */
  private synchronized Instances sample(int iteration, int number)
    throws Exception {
    int seed = m_Seed;
    m_Seed += number * m_NumIterations; // a seed that no other sample has
    try {
      return super.getTrainingSet(iteration);
    } finally {
      m_Seed = seed;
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
        sum += ((SelectiveTree) tree).treesGrown();
      }
    }
    return sum;
  }

  @Override
  public String toString() {
    String text = super.toString().replaceFirst("RandomForest",
      "SelectiveForest");
    if (m_Classifiers == null || getRequiredAttributes().isEmpty()) {
      return text;
    }
    return text + "\n\nEvery tree splits on: " + getRequiredAttributes()
      + "\nTrees grown in total, discarded ones included: " + treesGrown()
      + "\n";
  }

  public String requiredAttributesTipText() {
    return tree().requiredAttributesTipText();
  }

  public String getRequiredAttributes() {
    return tree().getRequiredAttributes();
  }

  /**
   * Sets the attributes that every tree must split on.
   *
   * @param names attribute names, separated by commas
   */
  public void setRequiredAttributes(String names) {
    tree().setRequiredAttributes(names);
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

  private SelectiveTree tree() {
    return (SelectiveTree) getClassifier();
  }

  public static void main(String[] args) {
    runClassifier(new SelectiveForest(), args);
  }
}
