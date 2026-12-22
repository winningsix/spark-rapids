#!/usr/bin/env bash
#
# Copyright (c) 2026, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Check the integrated policies against the Spark SPI checkout.
# Run build/sbt sql/package sql/Test/compile in the Spark SPI checkout first.
set -euo pipefail
spark=$(realpath "${1:?Specify the Spark SPI checkout}")
plugin=$(realpath "${2:?Specify the unshaded spark500 SQL plugin jar}")
shift 2
cd "$(dirname "$0")/.."
mkdir -p target
out=$(mktemp -d "$PWD/target/spi.XXXXXXXX")
mkdir "$out/main" "$out/test"

# Use the exact Spark build for both scalac and the runner, never Maven's RTM Spark snapshots.
sparkcp=$(cat "$spark/sql/core/target/streams/test/dependencyClasspath/_global/streams/export")
mvn -f scala2.13/pom.xml -pl sql-plugin -Dbuildver=500 "$@" dependency:build-classpath \
  -Dmdep.outputFile="$out/plugin.cp"
deps=$(tr : '\n' < "$out/plugin.cp" | grep -v '/org/apache/spark/' | paste -sd:)
cp="$sparkcp:$plugin:$deps"
java -cp "$cp" scala.tools.nsc.Main -classpath "$cp" -Werror -Wunused:imports \
  -d "$out/test" tests/src/test/spark500/scala/org/apache/spark/sql/rapids/shims/RapidsSparkSqlExtensionPoliciesSuite.scala
cd "$out"
java --add-modules=jdk.incubator.vector --add-opens=java.base/java.nio=ALL-UNNAMED \
  --add-opens=java.base/sun.nio.ch=ALL-UNNAMED -cp "$out/test:$cp" \
  org.scalatest.tools.Runner -oWDF \
  -s org.apache.spark.sql.rapids.shims.RapidsSparkSqlExtensionPoliciesSuite
