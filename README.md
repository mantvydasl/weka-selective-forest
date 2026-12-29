# MustHaveForest for WEKA

[![build](../../actions/workflows/build.yml/badge.svg)](../../actions/workflows/build.yml)

A random forest that keeps only the trees that use the attributes (variables) you require.

In a normal random forest, each split chooses from a few attributes picked at random. So even an attribute that you know is important is missing from many trees. MustHaveForest grows normal random trees, throws away every tree that does not split on all required attributes, and grows a new one in its place.

Nothing else is forced:

- A required attribute can be anywhere in the tree, and it can be used more than once.
- All other attributes stay random.
- Without required attributes, the forest is exactly the same as WEKA's RandomForest.

It works with WEKA 3.8.1, 3.9.1 and newer, and it does not change any WEKA files.

## Install

1. Download `mustHaveForest-1.0.0.zip` from the [latest release](../../releases/latest). Do not unpack it. The files called "Source code" on that page are not WEKA packages.
2. Start WEKA and open **Tools > Package manager**.
3. Click **File/URL** at the top right, then **Browse...**. Select the zip file and click **OK**.
4. Restart WEKA.

Or in a command window:

```
java -cp weka.jar weka.core.WekaPackageManager -install-package mustHaveForest-1.0.0.zip
```

## Use

In the Explorer:

1. Open your data and go to **Classify > Choose > trees > MustHaveForest**.
2. Click the text next to **Choose** to open the settings.
3. Type the names of the required attributes in `mustHave`, separated by commas, for example `petallength,petalwidth`.
4. Click **OK**, then **Start**.

The output says how many trees were needed:

```
Every tree splits on: petallength,petalwidth
Trees grown in total, discarded ones included: 105
```

In a command window:

```
java -cp weka.jar --add-opens=java.base/java.lang=ALL-UNNAMED weka.Run .MustHaveForest -t iris.arff -must-have petallength,petalwidth
```

In Java, with `weka.jar` and `mustHaveForest.jar` (it is inside the zip file) on the class path:

```java
MustHaveForest forest = new MustHaveForest();
forest.setMustHave("petallength,petalwidth");
forest.buildClassifier(data);
```

## Settings

| In the window | Command line | Meaning |
|---|---|---|
| `mustHave` | `-must-have` | Names of the required attributes, separated by commas. Upper and lower case matter. |
| `maxTries` | `-max-tries` | Safety stop, 1000 by default. Training stops with an error if this many trees in a row miss a required attribute. |

All other settings are the ones of RandomForest. `MustHaveTree` is the single tree inside the forest. You can also use it alone.

**Many attributes:** with hundreds or thousands of attributes, most trees are thrown away and training gets slow. Raise `numFeatures`, so that each split can choose from more attributes.

An attribute with a comma in its name cannot be required. Rename it first.

## Does it help?

That depends on your data. In simulations, it made fewer errors than RandomForest when the required attributes were informative and no other attribute could replace them. It made more errors when many other attributes were informative too. With few attributes or many rows, nearly every tree uses the required attributes anyway, so there is little difference.

Choose the required attributes from earlier knowledge or from other data, not from the data that you test on. Otherwise the result looks better than it really is.

To compare both forests on your data, use WEKA's Experimenter:

1. **Setup:** click **New** and add your data set. Add RandomForest and MustHaveForest as algorithms.
2. **Run:** click **Start**.
3. **Analyse:** click **Experiment**, choose `Area_under_ROC` or `Percent_correct` as the comparison field, and click **Perform test**.

## "number expected": a WEKA problem in some languages

This is a problem in WEKA itself. It was seen in all tested versions up to 3.9.7 with Java 9 and newer. If the computer uses, for example, the Lithuanian, Estonian, Finnish, Swedish or Norwegian number format, WEKA saves negative numbers with a special minus sign that it cannot read back. Saved data files and Experimenter results can then fail with the message "number expected". Training a MustHaveForest is not affected.

To avoid it, let Java use the English number format, then restart WEKA:

- Windows: `setx JDK_JAVA_OPTIONS "-Duser.language=en -Duser.country=US"`
- macOS and Linux: `export JDK_JAVA_OPTIONS="-Duser.language=en -Duser.country=US"`

This applies to all Java programs that you start afterwards.

## Build and test

You need a JDK (Java development kit), version 11 or newer. The Java inside WEKA is not enough, because it cannot compile. Everything else is downloaded the first time.

Open a command window in the folder of this repository and type:

- Windows: `mvnw verify`
- macOS and Linux: `./mvnw verify`

If Java is not found, or if it is the wrong one, first set the folder of your JDK. For example, on Windows:

```
set "JAVA_HOME=C:\Program Files\Eclipse Adoptium\jdk-21"
```

This compiles the code and runs the tests, once in the language of the computer and once in Lithuanian. Then it installs the finished package in an empty WEKA in a temporary folder and trains a forest there. Your own WEKA is not changed. At the end, it must say `BUILD SUCCESS`. You find the package in the folder `target`.

GitHub does the same on Windows, macOS and Linux after every push.

To publish a new version, change `<version>` and `<package.date>` in `pom.xml` and push. Then create a release on GitHub with a tag like `v1.0.1`. GitHub adds the zip file to the release.

## License

GNU General Public License, version 3 or later, like WEKA. See [LICENSE](LICENSE).
