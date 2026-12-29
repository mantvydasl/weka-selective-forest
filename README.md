# SelectiveForest for WEKA

[![build](../../actions/workflows/build.yml/badge.svg)](../../actions/workflows/build.yml)

A random forest for [WEKA](https://ml.cms.waikato.ac.nz/weka) that keeps only the trees that use the attributes (variables) you require.

In a normal random forest, each split chooses from a few attributes picked at random. So even an attribute that you know is important is missing from many trees. SelectiveForest grows normal random trees, throws away every tree that does not split on all required attributes, and grows a new one in its place.

Nothing else is forced:

- A required attribute can be anywhere in the tree, and it can be used more than once.
- All other attributes stay random.
- Without required attributes, the forest is exactly the same as WEKA's RandomForest.

## What you need

| To do this | You need |
|---|---|
| Use it in WEKA | WEKA 3.8.1, 3.9.1 or newer, on Windows, macOS or Linux |
| Change the code on your computer | A JDK (Java development kit), version 11 or newer |
| Change the code on GitHub | Nothing. GitHub builds and tests every change |

You do not need Docker or conda.

## Install

1. Download `selectiveForest-1.0.0.zip` from the [latest release](../../releases/latest). Do not unpack it. The files called "Source code" on that page are not WEKA packages.
2. Start WEKA and open **Tools > Package manager**.
3. Click **File/URL** at the top right, then **Browse...**. Select the zip file and click **OK**.
4. Restart WEKA.

The package does not change any files of WEKA. To install it in a command window instead, type:

```
java -cp weka.jar weka.core.WekaPackageManager -install-package selectiveForest-1.0.0.zip
```

## Use

1. In WEKA's Explorer, open your data and go to **Classify > Choose > trees > SelectiveForest**.
2. Click the text next to **Choose** to open the settings.
3. Type the names of the required attributes in `requiredAttributes`, separated by commas.
4. Click **OK**, then **Start**.

This example uses the file `iris.arff` from WEKA's `data` folder:

<p><img src="docs/settings.png" width="380" alt="The settings of SelectiveForest in WEKA. The field requiredAttributes contains petallength,petalwidth."></p>

The output says how many trees were needed:

```
Every tree splits on: petallength,petalwidth
Trees grown in total, discarded ones included: 105
```

The same in a command window:

```
java -cp weka.jar --add-opens=java.base/java.lang=ALL-UNNAMED weka.Run .SelectiveForest -t iris.arff -required-attributes petallength,petalwidth
```

And in Java, with `weka.jar` and `selectiveForest.jar` (it is inside the zip file) on the class path:

```java
SelectiveForest forest = new SelectiveForest();
forest.setRequiredAttributes("petallength,petalwidth");
forest.buildClassifier(data);
```

### Settings

- `requiredAttributes` (command line: `-required-attributes`): the names of the required attributes, separated by commas. Upper and lower case matter.
- `maxTries` (command line: `-max-tries`): safety stop, 1000 by default. Training stops with an error if this many trees in a row miss a required attribute.

All other settings are the ones of RandomForest. `SelectiveTree` is the single tree inside the forest. You can also use it alone.

**Many attributes:** with hundreds or thousands of attributes, most trees are thrown away and training gets slow. Raise `numFeatures`, so that each split can choose from more attributes.

An attribute with a comma in its name cannot be required. Rename it first.

## Does it help?

That depends on your data. In simulations, it made fewer errors than RandomForest when the required attributes were informative and no other attribute could replace them. It made more errors when many other attributes were informative too. With few attributes or many rows, nearly every tree uses the required attributes anyway, so there is little difference.

Choose the required attributes from earlier knowledge or from other data, not from the data that you test on. Otherwise the result looks better than it really is.

To compare both forests on your data, use WEKA's Experimenter:

1. **Setup:** click **New** and add your data set. Add RandomForest and SelectiveForest as algorithms.
2. **Run:** click **Start**.
3. **Analyse:** click **Experiment**, choose `Area_under_ROC` or `Percent_correct` as the comparison field, and click **Perform test**.

## "number expected": a WEKA problem in some languages

This is a problem in WEKA itself. It was seen in all tested versions up to 3.9.7 with Java 9 and newer. If the computer uses, for example, the Lithuanian, Estonian, Finnish, Swedish or Norwegian number format, WEKA saves negative numbers with a special minus sign that it cannot read back. Saved data files and Experimenter results can then fail with the message "number expected". Training a SelectiveForest is not affected.

To avoid it, let Java use the English number format, then restart WEKA:

- Windows: `setx JDK_JAVA_OPTIONS "-Duser.language=en -Duser.country=US"`
- macOS and Linux: `export JDK_JAVA_OPTIONS="-Duser.language=en -Duser.country=US"`

This applies to all Java programs that you start afterwards.

## Change and test the code

You need a JDK (Java development kit), version 11 or newer. The Java inside WEKA is not enough, because it cannot compile. Everything else is downloaded the first time.

Open a command window in the folder of this repository and type:

- Windows: `mvnw verify`
- macOS and Linux: `sh mvnw verify`

At the end, it must say `BUILD SUCCESS`. The finished package is then in the folder `target`.

This runs all tests, once in the language of the computer and once in Lithuanian. Then it installs the package in an empty WEKA in a temporary folder and trains a forest there. Your own WEKA is not changed.

**If Java is not found, or if it is the wrong one,** first set the folder of your JDK. For example, on Windows:

```
set "JAVA_HOME=C:\Program Files\Eclipse Adoptium\jdk-21"
```

**If you have no JDK,** install one, for example from [Adoptium](https://adoptium.net). If you use conda, this works too:

```
conda create -n selectiveforest -c conda-forge openjdk=21
conda activate selectiveforest
```

After every push, GitHub runs the same tests on Windows, macOS and Linux, with new and old versions of WEKA and Java.

### Publish a new version

1. Change `<version>` in `pom.xml` and push.
2. Create a release on GitHub. As the tag, type `v` and the version, for example `v1.0.1`.

GitHub tests the code again and adds the zip file for WEKA to the release after a few minutes.

## License

SelectiveForest is free software under the GNU General Public License, version 3 or later. See [LICENSE](LICENSE). WEKA uses the same license, and SelectiveForest extends classes of WEKA.

The build scripts `mvnw` and `mvnw.cmd` come from the [Apache Maven Wrapper](https://github.com/apache/maven-wrapper) and are under the [Apache License 2.0](.mvn/wrapper/LICENSE). `mvnw.cmd` has one change, which is marked in the file. The scripts are not part of the WEKA package.
