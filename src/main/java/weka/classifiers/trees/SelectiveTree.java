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
 *    SelectiveTree.java
 *    Copyright (C) 2026 SelectiveForest contributors
 */

package weka.classifiers.trees;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Enumeration;
import java.util.List;
import java.util.Random;
import java.util.Vector;

import weka.core.Attribute;
import weka.core.Instances;
import weka.core.Option;
import weka.core.Utils;
import weka.core.WekaException;

/**
 * A random tree that splits on every attribute in a given list.
 * <p>
 * The tree is grown by WEKA's own {@link RandomTree}. If it does not split on
 * all required attributes, it is thrown away, and a new tree is grown with
 * other random numbers. Nothing else is forced: chance decides where and how
 * often the required attributes are used, and which other attributes are used.
 * <p>
 * This is the tree inside {@link SelectiveForest}.
 */
public class SelectiveTree extends RandomTree {

  private static final long serialVersionUID = 1L;

  private static final int DEFAULT_MAX_TRIES = 1000;

  /** Names of the required attributes, separated by commas. */
  protected String m_RequiredAttributes = "";

  /** The search stops with an error after this many trees. */
  protected int m_MaxTries = DEFAULT_MAX_TRIES;

  /** Number of trees grown for the current model, discarded ones included. */
  protected int m_TreesGrown;

  /** Whether the current model splits on all required attributes. */
  protected boolean m_HasAll;

  /** Gives other random rows. The forest sets this before the training. */
  transient java.util.concurrent.Callable<Instances> m_NewSample;

  @Override
  public String globalInfo() {
    return "Random tree that splits on every attribute in a given list. It is "
      + "grown like RandomTree. A tree without all required attributes is "
      + "thrown away, and a new one is grown with other random numbers.";
  }

  /** Grows random trees until one of them splits on all required attributes. */
  @Override
  public void buildClassifier(Instances data) throws Exception {
    int[] required = findAttributes(m_RequiredAttributes, data);
    boolean importanceWanted = getComputeImpurityDecreases();
    int seed = getSeed();
    Random otherSeeds = new Random(seed);
    m_TreesGrown = 0;
    m_HasAll = false;

    // With this setting, WEKA counts how often a tree uses each attribute
    setComputeImpurityDecreases(true);
    try {
      while (!m_HasAll) {
        if (m_TreesGrown >= m_MaxTries) {
          // No luck with these rows, so take new ones for each further try
          if (m_NewSample == null || m_TreesGrown - m_MaxTries == m_MaxTries) {
            checkFound(); // stops with an error
          }
          data = m_NewSample.call();
        }
        super.buildClassifier(data); // the first tree is WEKA's normal tree
        m_TreesGrown++;
        m_HasAll = usesAll(required);
        setSeed(otherSeeds.nextInt());
      }
    } finally {
      setSeed(seed);
      setComputeImpurityDecreases(importanceWanted);
      if (!importanceWanted) {
        m_impurityDecreasees = null; // large if there are many attributes
      }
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

  private boolean usesAll(int[] attributes) {
    for (int attribute : attributes) {
      if (getImpurityDecreases()[attribute][1] == 0) {
        return false;
      }
    }
    return true;
  }

  /** Throws an error if the current model does not have all attributes. */
  void checkFound() throws WekaException {
    if (!m_HasAll) {
      throw new WekaException("requiredAttributes: none of " + m_TreesGrown
        + " trees splits on all of these attributes: " + m_RequiredAttributes
        + ". Raise numFeatures (now " + getKValue() + ") or maxTries.");
    }
  }

  /** Finds the positions of the attributes with the given names. */
  static int[] findAttributes(String names, Instances data)
    throws WekaException {
    List<Integer> positions = new ArrayList<>();
    for (String name : names.split(",")) {
      name = name.trim();
      if (name.isEmpty()) {
        continue;
      }
      Attribute attribute = data.attribute(name);
      if (attribute == null) {
        throw new WekaException("requiredAttributes: the data has no attribute "
          + "called '" + name + "'. Upper and lower case matter.");
      }
      if (attribute.index() == data.classIndex()) {
        throw new WekaException("requiredAttributes: '" + name
          + "' is the class, so trees cannot split on it.");
      }
      positions.add(attribute.index());
    }
    return positions.stream().mapToInt(Integer::intValue).toArray();
  }

  /**
   * Number of trees grown for the current model, discarded ones included.
   *
   * @return the number of trees, or 0 without a model
   */
  public int treesGrown() {
    return m_TreesGrown;
  }

  public String requiredAttributesTipText() {
    return "Names of the attributes that every tree must split on, separated "
      + "by commas, for example: petallength,petalwidth. A tree without all "
      + "of them is thrown away and replaced. Leave this empty for normal "
      + "random trees.";
  }

  public String getRequiredAttributes() {
    return m_RequiredAttributes;
  }

  /**
   * Sets the attributes that every tree must split on.
   *
   * @param names attribute names, separated by commas
   */
  public void setRequiredAttributes(String names) {
    m_RequiredAttributes = names == null ? "" : names.trim();
  }

  public String maxTriesTipText() {
    return "Safety stop. If this many trees in a row do not split on all "
      + "required attributes, training stops with an error.";
  }

  public int getMaxTries() {
    return m_MaxTries;
  }

  /**
   * Sets how many trees to grow for one place in the forest before giving up.
   *
   * @param maxTries at least 1
   */
  public void setMaxTries(int maxTries) {
    if (maxTries < 1) {
      throw new IllegalArgumentException("maxTries must be at least 1.");
    }
    m_MaxTries = maxTries;
  }

  @Override
  public Enumeration<Option> listOptions() {
    Vector<Option> options = new Vector<>();
    options.add(new Option("\tNames of the attributes that every tree must "
      + "split on,\n\tseparated by commas. (default none)",
      "required-attributes", 1, "-required-attributes <names>"));
    options.add(new Option("\tStop with an error if this many trees in a row "
      + "do not\n\tsplit on all of them. (default " + DEFAULT_MAX_TRIES + ")",
      "max-tries", 1, "-max-tries <num>"));
    options.addAll(Collections.list(super.listOptions()));
    return options.elements();
  }

  @Override
  public String[] getOptions() {
    List<String> options = new ArrayList<>();
    if (!m_RequiredAttributes.isEmpty()) {
      options.add("-required-attributes");
      options.add(m_RequiredAttributes);
    }
    options.add("-max-tries");
    options.add(String.valueOf(m_MaxTries));
    Collections.addAll(options, super.getOptions());
    return options.toArray(new String[0]);
  }

  @Override
  public void setOptions(String[] options) throws Exception {
    setRequiredAttributes(Utils.getOption("required-attributes", options));
    String maxTries = Utils.getOption("max-tries", options);
    setMaxTries(maxTries.isEmpty() ? DEFAULT_MAX_TRIES
      : Integer.parseInt(maxTries));
    super.setOptions(options);
  }

  public static void main(String[] args) {
    runClassifier(new SelectiveTree(), args);
  }
}
