# Midnight Street Rush

A Java 17 Swing race simulation. The Java project is isolated from the
GreenTrade AI Python application in the repository root.

## Requirements

- JDK 17 or newer
- Maven 3.8 or newer

## Build and run

From this directory:

```powershell
mvn clean package
java -jar target\midnight-street-rush-1.0.0.jar
```

The setup screen lets you choose the number of cars, their speeds, the finish
distance, the turn quantum, and whether bonus features are enabled. On a
headless machine, run the jar in a terminal; it prompts for those settings
instead of opening Swing windows.

Optional car artwork can be added as PNG files in an `img` directory in the
working directory. Filenames are the lowercase car tags; the game draws its
built-in cars when an image is unavailable.
