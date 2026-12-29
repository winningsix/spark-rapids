/*
 * Copyright (c) 2019-2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.nvidia.spark.rapids

import java.lang.reflect.InvocationTargetException
import java.net.URL
import java.time.ZoneId
import java.util.{HashMap, Map => JavaMap, Properties}
import java.util.concurrent.ConcurrentHashMap

import scala.collection.JavaConverters._
import scala.collection.mutable
import scala.sys.process._
import scala.util.Try

import ai.rapids.cudf.{Cuda, CudaException, CudaFatalException, CudfException, MemoryCleaner, NvtxColor, NvtxRange}
import com.nvidia.spark.DFUDFPlugin
import com.nvidia.spark.rapids.RapidsConf.AllowMultipleJars
import com.nvidia.spark.rapids.RapidsPluginUtils.buildInfoEvent
import com.nvidia.spark.rapids.ScalableTaskCompletion.onTaskCompletion
import com.nvidia.spark.rapids.filecache.{FileCache, FileCacheLocalityManager, FileCacheLocalityMsg}
import com.nvidia.spark.rapids.io.async.TrafficController
import com.nvidia.spark.rapids.jni.{GpuTimeZoneDB, Hash, JSONUtils, RmmSpark, TaskPriority}
import com.nvidia.spark.rapids.parquet.HybridScanPipeline
import com.nvidia.spark.rapids.perf.HistoryHeuristics
import com.nvidia.spark.rapids.python.PythonWorkerSemaphore
import com.nvidia.spark.rapids.shims.ShuffleManagerShimUtils
import org.apache.commons.lang3.exception.ExceptionUtils

import org.apache.spark.{ExceptionFailure, SparkConf, SparkContext, TaskContext, TaskFailedReason}
import org.apache.spark.api.plugin.{DriverPlugin, ExecutorPlugin, PluginContext, SparkPlugin}
import org.apache.spark.internal.Logging
import org.apache.spark.serializer.{JavaSerializer, KryoSerializer}
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.rules.Rule
import org.apache.spark.sql.execution._
import org.apache.spark.sql.internal.StaticSQLConf
import org.apache.spark.sql.rapids.{GpuFileSourceScanExec, GpuShuffleEnv, GpuShuffleRegistry,
  ShuffleCleanupListener, UcxSqlEndListener, XxHash64Utils}
import org.apache.spark.sql.rapids.execution.{GpuBroadcastExchangeExecBase, TrampolineUtil}

class PluginException(msg: String) extends RuntimeException(msg)

case class CudfVersionMismatchException(errorMsg: String) extends PluginException(errorMsg)

object RapidsShuffleManagerAutoConfigurator {
  private val SHUFFLE_MANAGER_KEY = "spark.shuffle.manager"
  private val SHUFFLE_INCREMENTAL_MANAGER_KEY = "spark.shuffle.manager.incremental"
  private val SHUFFLE_DATA_IO_PLUGIN_KEY = "spark.shuffle.sort.io.plugin.class"
  private val RAPIDS_SHUFFLE_DATA_IO_CLASS_SUFFIX = "RapidsLocalDiskShuffleDataIO"
  private val DATAPROC_ENGINE_KEY = "spark.dataproc.engine"

  def configure(conf: SparkConf): Unit = {
    if (ShuffleManagerShimUtils.supportsAutoConfiguration &&
        !conf.contains(DATAPROC_ENGINE_KEY) &&
        conf.getOption(SHUFFLE_DATA_IO_PLUGIN_KEY)
          .forall(_.endsWith(RAPIDS_SHUFFLE_DATA_IO_CLASS_SUFFIX))) {
      if (!conf.contains(SHUFFLE_MANAGER_KEY)) {
        conf.set(SHUFFLE_MANAGER_KEY, ShimLoader.getRapidsShuffleManagerClass)
      }
      if (!conf.contains(SHUFFLE_INCREMENTAL_MANAGER_KEY) &&
          org.apache.spark.sql.rapids.shims.PipelinedShuffleShims.supportsUcxPipelinedAutoConfig &&
          conf.getOption(RapidsConf.SHUFFLE_MANAGER_MODE.key)
            .exists(_.equalsIgnoreCase("UCX"))) {
        conf.set(
          SHUFFLE_INCREMENTAL_MANAGER_KEY,
          ShimLoader.getRapidsPipelinedShuffleManagerClass)
      }
    }
  }
}

case class ColumnarOverrideRules(sparkSession: SparkSession) extends ColumnarRule with Logging {
  lazy val overrides: Rule[SparkPlan] = GpuOverrides(sparkSession)
  lazy val overrideTransitions: Rule[SparkPlan] = new GpuTransitionOverrides(sparkSession)

  override def preColumnarTransitions : Rule[SparkPlan] = overrides

  override def postColumnarTransitions: Rule[SparkPlan] = overrideTransitions
}

object RapidsPluginUtils extends Logging {
  val CUDF_PROPS_FILENAME = "cudf-java-version-info.properties"
  val JNI_PROPS_FILENAME = "cudf-spark-jni-version-info.properties"
  val PLUGIN_PROPS_FILENAME = "rapids4spark-version-info.properties"
  private val PRIVATE_PROPS_FILENAME = "cudf-spark-private-version-info.properties"

  private val SQL_PLUGIN_NAME = classOf[SQLExecPlugin].getName
  private val UDF_PLUGIN_NAME = "com.nvidia.spark.udf.Plugin"
  private val DFUDF_PLUGIN_NAME = classOf[DFUDFPlugin].getName
  private val SQL_PLUGIN_CONF_KEY = StaticSQLConf.SPARK_SESSION_EXTENSIONS.key
  private val SERIALIZER_CONF_KEY = "spark.serializer"
  private val JAVA_SERIALIZER_NAME = classOf[JavaSerializer].getName
  private val KRYO_SERIALIZER_NAME = classOf[KryoSerializer].getName
  private val KRYO_REGISTRATOR_KEY = "spark.kryo.registrator"
  private val KRYO_REGISTRATOR_NAME = classOf[GpuKryoRegistrator].getName
  private val EXECUTOR_CORES_KEY = "spark.executor.cores"
  private val TASK_GPU_AMOUNT_KEY = "spark.task.resource.gpu.amount"
  private val EXECUTOR_GPU_AMOUNT_KEY = "spark.executor.resource.gpu.amount"
  private val SPARK_MASTER = "spark.master"
  private val SPARK_RAPIDS_REPO_URL = "https://github.com/NVIDIA/spark-rapids"

  lazy val buildInfoEvent = SparkRapidsBuildInfoEvent(
    sparkRapidsBuildInfo = loadProps(PLUGIN_PROPS_FILENAME),
    sparkRapidsJniBuildInfo = loadProps(JNI_PROPS_FILENAME),
    cudfBuildInfo = loadProps(CUDF_PROPS_FILENAME),
    sparkRapidsPrivateBuildInfo =loadProps(PRIVATE_PROPS_FILENAME)
  )

  {
    logInfo(s"RAPIDS Accelerator build: ${buildInfoEvent.sparkRapidsBuildInfo}")
    logInfo(s"RAPIDS Accelerator JNI build: ${buildInfoEvent.sparkRapidsJniBuildInfo}")
    logInfo(s"cudf build: ${buildInfoEvent.cudfBuildInfo}")
    logInfo(s"RAPIDS Accelerator Private ${buildInfoEvent.sparkRapidsPrivateBuildInfo}")
    val pluginVersion = buildInfoEvent.sparkRapidsBuildInfo.getOrElse("version", "UNKNOWN")
    val cudfVersion = buildInfoEvent.cudfBuildInfo.getOrElse("version", "UNKNOWN")
    val privateRev = buildInfoEvent.sparkRapidsPrivateBuildInfo.getOrElse("revision", "UNKNOWN")
    logWarning(s"RAPIDS Accelerator $pluginVersion using cudf ${cudfVersion}, " +
      s"private revision ${privateRev}")
  }

  val extraPlugins = getExtraPlugins

  def logPluginMode(conf: RapidsConf): Unit = {
    if (conf.isSqlEnabled && conf.isSqlExecuteOnGPU) {
      logWarning("RAPIDS Accelerator is enabled, to disable GPU " +
        s"support set `${RapidsConf.SQL_ENABLED}` to false.")

      if (conf.explain != "NONE") {
        logWarning(s"spark.cudf.sql.explain is set to `${conf.explain}`. Set it to 'NONE' to " +
          "suppress the diagnostics logging about the query placement on the GPU.")
      }

    } else if (conf.isSqlEnabled && conf.isSqlExplainOnlyEnabled) {
      logWarning("RAPIDS Accelerator is in explain only mode, to disable " +
        s"set `${RapidsConf.SQL_ENABLED}` to false. To change the mode, " +
        s"restart the application and change `${RapidsConf.SQL_MODE}`.")
    } else {
      logWarning("RAPIDS Accelerator is disabled, to enable GPU " +
        s"support set `${RapidsConf.SQL_ENABLED}` to true.")
    }

    if (conf.isUdfCompilerEnabled) {
      logWarning("Experimental RAPIDS UDF compiler is enabled, in case of related failures " +
      s"disable it by setting `${RapidsConf.UDF_COMPILER_ENABLED}` to false. " +
      "More information is available at " +
      "https://docs.nvidia.com/spark-rapids/user-guide/latest/faq.html#" +
      "automatic-translation-of-scala-udfs-to-apache-spark-operations" )
    }
  }

  private[rapids] def isMainJarResource(url: URL, propName: String): Boolean = {
    val path = url.toString
    val submoduleJar = """.*(cudf-spark|rapids-4-spark)-[^/!]*_2\.(12|13)-[^/!]*\.jar!/.*"""
    path.endsWith(s"!/$propName") && !path.matches(submoduleJar)
  }

  private def detectMultipleJar(propName: String, jarName: String, conf: RapidsConf): Unit = {
    val classloader = ShimLoader.getShimClassLoader()
    val possibleRapidsJarURLs = classloader.getResources(propName).asScala.toSet.toSeq
      .filter(isMainJarResource(_, propName))
    val revisionRegex = "revision=(.*)".r
    val revisionMap: Map[String, Seq[URL]] = possibleRapidsJarURLs.map { url =>
      val versionInfo = scala.io.Source.fromURL(url).getLines().toSeq
      val revision = versionInfo
        .collect {
          case revisionRegex(revision) => revision
        }
        .headOption
        .getOrElse("UNKNOWN")
      (revision, url)
    }.groupBy(_._1).mapValues(_.map(_._2)).toMap
    lazy val rapidsJarsVersMsg = revisionMap.map {
      case (revision, urls) => {
        s"revison: $revision" + urls.map {
          url => "\n\tjar URL: " + url.toString.split("!").head + "\n\t" +
              scala.io.Source.fromURL(url).getLines().toSeq.mkString("\n\t")
        }.mkString + "\n"
      }
    }.mkString
    lazy val msg = s"Multiple $jarName jars found in the classpath:\n$rapidsJarsVersMsg" +
        s"Please make sure there is only one $jarName jar in the classpath. "

    // revisionMap.size could be 0 when debugging in IDE, so allow it in that case
    conf.allowMultipleJars match {
      case AllowMultipleJars.ALWAYS =>
        if (revisionMap.size > 1 || revisionMap.values.exists(_.size != 1)) {
          logWarning(msg)
        }
      case AllowMultipleJars.SAME_REVISION =>
        val recommended = "If it is impossible to fix the classpath you can suppress the " +
              s"error by setting ${RapidsConf.ALLOW_MULTIPLE_JARS.key} to ALWAYS, but this " +
              s"can cause unpredictable behavior as the plugin may pick up the wrong jar."
        require(revisionMap.size <= 1, msg + recommended)
        if (revisionMap.values.exists(_.size != 1)) {
          logWarning(msg + recommended)
        }
      case AllowMultipleJars.NEVER =>
        val recommended = "If it is impossible to fix the classpath you can suppress the " +
            s"error by setting ${RapidsConf.ALLOW_MULTIPLE_JARS.key} to SAME_REVISION or ALWAYS." +
            " But setting it to ALWAYS can cause unpredictable behavior as the plugin may pick " +
            "up the wrong jar."
        require(revisionMap.size <= 1 && revisionMap.values.forall(_.size == 1), msg + recommended)
    }
  }

  def detectMultipleJars(conf: RapidsConf): Unit = {
    detectMultipleJar(PLUGIN_PROPS_FILENAME, "cudf-spark", conf)
    detectMultipleJar(JNI_PROPS_FILENAME, "cudf-spark-jni", conf)
    detectMultipleJar(CUDF_PROPS_FILENAME, "cudf", conf)
  }

  // This assumes Apache Spark logic, if CSPs are setting defaults differently, we may need
  // to handle.
  def estimateCoresOnExec(conf: SparkConf): Int = {
    val executorCoreConfOption = conf.getOption(RapidsPluginUtils.EXECUTOR_CORES_KEY)
    val masterOption = conf.getOption(RapidsPluginUtils.SPARK_MASTER)
    val numCores = masterOption match {
      case Some(m) =>
        m match {
          case "yarn" =>
            executorCoreConfOption.map(_.toInt).getOrElse(1)
          case m if m.startsWith("k8s") =>
            executorCoreConfOption.map(_.toInt).getOrElse(1)
          case m if m.startsWith("spark") =>
            // STANDALONE
            executorCoreConfOption.map(_.toInt).getOrElse(Runtime.getRuntime.availableProcessors)
          case m if m.startsWith("local-cluster") =>
            TrampolineUtil.getCoresInLocalMode(m, conf)
          case m if m.startsWith("local") =>
            TrampolineUtil.getCoresInLocalMode(m, conf)
          case _ =>
            val coresToUse = executorCoreConfOption.map(_.toInt).getOrElse(1)
            logWarning(s"Master: $m is unknown, number of " +
              s"cores is set to $coresToUse")
            coresToUse
        }
      case None =>
        // master not set
        val coresToUse = executorCoreConfOption.map(_.toInt).getOrElse(1)
        logWarning(s"Master is not set, number of cores is set to $coresToUse")
        coresToUse
    }
    logInfo(s"Estimated number of cores is $numCores")
    numCores
  }

  def fixupConfigsOnDriver(conf: SparkConf): Unit = {
    RapidsShuffleManagerAutoConfigurator.configure(conf)

    val plugins = Array(SQL_PLUGIN_NAME, UDF_PLUGIN_NAME, DFUDF_PLUGIN_NAME)
    // First add in the SQL executor plugin because that is what we need at a minimum
    if (conf.contains(SQL_PLUGIN_CONF_KEY)) {
      for (pluginName <- plugins){
        val previousValue = conf.get(SQL_PLUGIN_CONF_KEY).split(",").map(_.trim)
        if (!previousValue.contains(pluginName)) {
          conf.set(SQL_PLUGIN_CONF_KEY, (previousValue :+ pluginName).mkString(","))
        } else {
          conf.set(SQL_PLUGIN_CONF_KEY, previousValue.mkString(","))
        }
      }
    } else {
      conf.set(SQL_PLUGIN_CONF_KEY, plugins.mkString(","))
    }

    val serializer = conf.get(SERIALIZER_CONF_KEY, JAVA_SERIALIZER_NAME)
    if (KRYO_SERIALIZER_NAME.equals(serializer)) {
      if (conf.contains(KRYO_REGISTRATOR_KEY)) {
        if (!KRYO_REGISTRATOR_NAME.equals(conf.get(KRYO_REGISTRATOR_KEY)) ) {
          logWarning("The RAPIDS Accelerator when used with Kryo needs to register some " +
              s"serializers using $KRYO_REGISTRATOR_NAME. Please call it from your registrator " +
              " to let the plugin work properly.")
        } // else it is set and we are good to go
      }  else {
        // We cannot set the kryo key here, it is not early enough to be picked up everywhere
        throw new UnsupportedOperationException("The RAPIDS Accelerator when used with Kryo " +
            "needs to register some serializers. Please set the spark config " +
            s"$KRYO_REGISTRATOR_KEY to $KRYO_REGISTRATOR_NAME or some operations may not work " +
            "properly.")
      }
    } else if (!JAVA_SERIALIZER_NAME.equals(serializer)) {
      throw new UnsupportedOperationException(s"$serializer is not a supported serializer for " +
          s"the RAPIDS Accelerator. Please disable the RAPIDS Accelerator or use a supported " +
          s"serializer ($JAVA_SERIALIZER_NAME, $KRYO_SERIALIZER_NAME).")
    }
    // set driver timezone
    conf.set(RapidsConf.DRIVER_TIMEZONE.key, ZoneId.systemDefault().normalized().toString)

    // If spark.cudf.sql.multiThreadedRead.numThreads is not set explicitly, then we derive it
    // from other settings. Otherwise, we keep the users' setting.
    val numThreadsKey = RapidsConf.MULTITHREAD_READ_NUM_THREADS.key
    if (!RapidsConf.contains(conf, numThreadsKey)) {
      // Derive it from spark.executor.cores, since spark.executor.cores is not set on all cluster
      // managers by default, we should judge whether if it's set explicitly.
      if (conf.contains(EXECUTOR_CORES_KEY)) {
        val numThreads = Math.max(RapidsConf.MULTITHREAD_READ_NUM_THREADS_DEFAULT,
          conf.get(EXECUTOR_CORES_KEY).toInt).toString
        conf.set(numThreadsKey, numThreads)
        logWarning(s"$numThreadsKey is set to $numThreads.")
      }
    }

    // If spark.task.resource.gpu.amount is larger than
    // (spark.executor.resource.gpu.amount / spark.executor.cores) then GPUs will be the limiting
    // resource for task scheduling, but we can only output the warning if executor cores is set
    // because this is happening on the driver so the number of cores in the runtime is not
    // relevant
    if (conf.contains(TASK_GPU_AMOUNT_KEY) &&
        conf.contains(EXECUTOR_GPU_AMOUNT_KEY) &&
        conf.contains(EXECUTOR_CORES_KEY)) {
      val taskGpuAmountSetByUser = conf.get(TASK_GPU_AMOUNT_KEY).toDouble
      val executorCores = conf.get(EXECUTOR_CORES_KEY).toDouble
      val executorGpuAmount = conf.get(EXECUTOR_GPU_AMOUNT_KEY).toDouble
      if (executorCores != 0 && taskGpuAmountSetByUser > executorGpuAmount / executorCores) {
        logWarning("The current setting of spark.task.resource.gpu.amount " +
        s"($taskGpuAmountSetByUser) is not ideal to get the best performance from the " +
        "RAPIDS Accelerator plugin. It's recommended to be 1/{executor core count} unless " +
        "you have a special use case.")
      }
    }
  }

  def loadProps(resourceName: String): Map[String, String] = {
    val classLoader = RapidsPluginUtils.getClass.getClassLoader
    val resource = classLoader.getResourceAsStream(resourceName)
    if (resource == null) {
      throw new PluginException(s"Could not find properties file $resourceName in the classpath")
    }
    val props = new Properties
    props.load(resource)
    props.asScala.toMap
  }

  private def loadExtensions[T <: AnyRef](extClass: Class[T], classes: Seq[String]): Seq[T] = {
    classes.flatMap { name =>
      try {
        val klass = TrampolineUtil.classForName[T](name)
        require(extClass.isAssignableFrom(klass),
          s"$name is not a subclass of ${extClass.getName()}.")
        Some(klass.getConstructor().newInstance())
      } catch {
        case _: NoSuchMethodException =>
          throw new NoSuchMethodException(
            s"$name did not have a zero-argument constructor or a" +
              " single-argument constructor that accepts SparkConf. Note: if the class is" +
              " defined inside of another Scala class, then its constructors may accept an" +
              " implicit parameter that references the enclosing class; in this case, you must" +
              " define the class as a top-level class in order to prevent this extra" +
              " parameter from breaking Spark's ability to find a valid constructor.")

        case e: InvocationTargetException =>
          e.getCause() match {
            case uoe: UnsupportedOperationException =>
              logDebug(s"Extension $name not being initialized.", uoe)
              logInfo(s"Extension $name not being initialized.")
              None

            case null => throw e
            case cause => throw cause
          }
      }
    }
  }

  /**
   * Find spark-rapids-extra-plugins files, and create plugin instances by reflection.
   * @return plugin instances defined in spark-rapids-extra-plugins files.
   */
  private def getExtraPlugins: Seq[SparkPlugin] = {
    val resourceName = "spark-rapids-extra-plugins"
    val classLoader = RapidsPluginUtils.getClass.getClassLoader
    val resourceUrls = classLoader.getResources(resourceName)
    // Somehow, it is possible that the definition of same Plugin occurs multiple times in the
    // resourceUrls. Therefore, deduplication work is essential in case of loading some plugins
    // repeatedly.
    val distinctResources = mutable.HashSet.empty[URL]
    while (resourceUrls.hasMoreElements) {
      val url = resourceUrls.nextElement()
      if (distinctResources.contains(url)) {
        logWarning(s"Found duplicated definition of ExtraPlugin: $url! Discarded it.")
      } else {
        distinctResources.add(url)
      }
    }

    if (distinctResources.isEmpty) {
      logDebug(s"Could not find file $resourceName in the classpath, not loading extra plugins")
      Seq.empty
    } else {
      distinctResources.iterator.flatMap { resourceUrl =>
        val source = scala.io.Source.fromURL(resourceUrl)
        val pluginClasses = source.getLines().toList
        source.close()
        loadExtensions(classOf[SparkPlugin], pluginClasses)
      }.toList
    }
  }

  /**
   * Extracts supported GPU architectures from the given properties file
   */
  private def getSupportedGpuArchitectures(props: Map[String, String], origin: String): Set[Int] = {
    props.getOrElse("gpu_architectures", sys.error(s"GPU architectures not found in $origin"))
      .split(";")
      .map(_.toInt)
      .toSet
  }

  /**
   * Checks if the current GPU architecture is supported by the spark-rapids-jni
   * and cuDF libraries.
   */
  def validateGpuArchitecture(): Unit = {
    val gpuArch = Cuda.getComputeCapabilityMajor * 10 + Cuda.getComputeCapabilityMinor
    validateGpuArchitectureInternal(gpuArch,
      getSupportedGpuArchitectures(buildInfoEvent.sparkRapidsJniBuildInfo, JNI_PROPS_FILENAME),
      getSupportedGpuArchitectures(buildInfoEvent.cudfBuildInfo, CUDF_PROPS_FILENAME))
  }

  /**
   * Checks the validity of the provided GPU architecture in the provided architecture set.
   *
   * See: https://docs.nvidia.com/cuda/ampere-compatibility-guide/index.html
   */
  def validateGpuArchitectureInternal(gpuArch: Int, jniSupportedGpuArchs: Set[Int],
      cudfSupportedGpuArchs: Set[Int]): Unit = {
    val supportedGpuArchs = jniSupportedGpuArchs.intersect(cudfSupportedGpuArchs)
    if (supportedGpuArchs.isEmpty) {
      val jniSupportedGpuArchsStr = jniSupportedGpuArchs.toSeq.sorted.mkString(", ")
      val cudfSupportedGpuArchsStr = cudfSupportedGpuArchs.toSeq.sorted.mkString(", ")
      throw new IllegalStateException(s"Compatibility check failed for GPU architecture " +
        s"$gpuArch. Supported GPU architectures by JNI: $jniSupportedGpuArchsStr and " +
        s"cuDF: $cudfSupportedGpuArchsStr. Please report this issue at $SPARK_RAPIDS_REPO_URL." +
        s" This check can be disabled by setting `spark.cudf.skipGpuArchitectureCheck` to" +
        s" `true`, but it may lead to functional failures.")
    }

    val minSupportedGpuArch = supportedGpuArchs.min
    // Check if the device architecture is supported
    if (gpuArch < minSupportedGpuArch) {
      throw new RuntimeException(s"Device architecture $gpuArch is unsupported." +
        s" Minimum supported architecture: $minSupportedGpuArch.")
    }
    val supportedMajorGpuArchs = supportedGpuArchs.map(_ / 10)
    val majorGpuArch = gpuArch / 10
    // Warn the user if the device's major architecture is not available
    if (!supportedMajorGpuArchs.contains(majorGpuArch)) {
      val supportedMajorArchStr = supportedMajorGpuArchs.toSeq.sorted.mkString(", ")
      logWarning(s"No precompiled binaries for device major architecture $majorGpuArch. " +
        "This may lead to expensive JIT compile on startup. " +
        s"Binaries available for architectures $supportedMajorArchStr.")
    }
  }

  /**
   * Runs each shutdown step even if prior steps fail. The first exception is primary; later
   * exceptions are added as suppressed. Rethrows the primary exception if any step failed.
   */
  def safeShutdown(steps: Seq[() => Unit]): Unit = {
    var shutdownException: Throwable = null
    steps.foreach { step =>
      try {
        step()
      } catch {
        case e: Throwable if shutdownException == null => shutdownException = e
        case e: Throwable => shutdownException.addSuppressed(e)
      }
    }
    if (shutdownException != null) {
      throw shutdownException
    }
  }
}

/**
 * The Spark driver plugin provided by the RAPIDS Spark plugin.
 */
class RapidsDriverPlugin extends DriverPlugin with Logging {
  var rapidsShuffleHeartbeatManager: RapidsShuffleHeartbeatManager = null
  var shuffleCleanupListener: ShuffleCleanupListener = null
  var ucxReclaimListener: UcxSqlEndListener = null
  private val historyMetricsManager = new HistoryMetricsManager
  private var historyMetricsSparkContext: SparkContext = _
  private var historyMetricsConfiguration: JavaMap[String, String] = _
  private var historyMetricsProviderName: String = _
  private lazy val extraDriverPlugins =
    RapidsPluginUtils.extraPlugins.map(_.driverPlugin()).filterNot(_ == null)

  override def receive(msg: Any): AnyRef = {
    msg match {
      case m: FileCacheLocalityMsg =>
        // handleMsg should not block current thread
        FileCacheLocalityManager.get.handleMsg(m)
      case RapidsExecutorStartupMsg(id) =>
        if (rapidsShuffleHeartbeatManager == null) {
          throw new IllegalStateException(
            s"Rpc message $msg received, but shuffle heartbeat manager not configured.")
        }
        rapidsShuffleHeartbeatManager.registerExecutor(id)
      case RapidsExecutorHeartbeatMsg(id) =>
        if (rapidsShuffleHeartbeatManager == null) {
          throw new IllegalStateException(
            s"Rpc message $msg received, but shuffle heartbeat manager not configured.")
        }
        rapidsShuffleHeartbeatManager.executorHeartbeat(id)
      case m: GpuCoreDumpMsg => GpuCoreDumpHandler.handleMsg(m)
      case m: ProfileMsg => ProfilerOnDriver.handleMsg(m)
      // Shuffle cleanup RPC messages
      case RapidsShuffleCleanupPollMsg(executorId) =>
        val manager = ShuffleCleanupManager.get
        if (manager != null) {
          manager.handlePoll(executorId)
        } else {
          RapidsShuffleCleanupResponseMsg(Array.empty)
        }
      case RapidsShuffleCleanupStatsMsg(executorId, stats) =>
        val manager = ShuffleCleanupManager.get
        if (manager != null) {
          manager.handleStats(executorId, stats)
        }
        null // No response needed for stats report
      case m: RapidsShuffleReclaimPollMsg => UcxShuffleReclaimDriver.handlePoll(m)
      case m: RapidsShuffleReclaimResultMsg =>
        UcxShuffleReclaimDriver.handleResult(m)
        null // No response needed for reclaim results
      case m => throw new IllegalStateException(s"Unknown message $m")
    }
  }

  override def init(
    sc: SparkContext, pluginContext: PluginContext): java.util.Map[String, String] = {
    val sparkConf = pluginContext.conf
    RapidsConf.warnAboutConfs(sc, sparkConf.getAll.map(_._1))
    RapidsPluginUtils.fixupConfigsOnDriver(sparkConf)
    val conf = new RapidsConf(sparkConf)
    RapidsPluginUtils.detectMultipleJars(conf)
    RapidsPluginUtils.logPluginMode(conf)
    GpuCoreDumpHandler.driverInit(sc, conf)
    ProfilerOnDriver.init(sc, conf)

    // Initialize ShuffleCleanupManager and listener for MULTITHREADED mode when:
    // 1. skipMerge is enabled
    // 2. ESS is disabled
    // 3. Off-heap memory limits are enabled
    //
    // Spark 4.x can call DriverPlugin.init before SparkEnv/shuffleManager are fully initialized,
    // so we must avoid SparkEnv-based checks here and use SparkConf instead.
    val isEssEnabledByConf =
      sparkConf.getBoolean(TrampolineUtil.shuffleServiceEnabledKey, false)
    if (conf.isMultiThreadedShuffleManagerMode && conf.isMultithreadedShuffleSkipMergeEnabled &&
        !isEssEnabledByConf && conf.offHeapLimitEnabled) {
      ShuffleCleanupManager.init(sc)
      shuffleCleanupListener = new ShuffleCleanupListener()
      sc.addSparkListener(shuffleCleanupListener)
      logInfo("ShuffleCleanupManager and listener initialized for MULTITHREADED shuffle mode " +
        "(skipMerge enabled, ESS disabled, off-heap limits on)")
    } else if (conf.isMultiThreadedShuffleManagerMode &&
        conf.isMultithreadedShuffleSkipMergeEnabled && isEssEnabledByConf) {
      logWarning("ShuffleCleanupManager disabled - External Shuffle Service (ESS) is enabled. " +
        "Disable ESS (spark.shuffle.service.enabled=false) to use skipMerge feature.")
    } else if (conf.isMultiThreadedShuffleManagerMode &&
        conf.isMultithreadedShuffleSkipMergeEnabled && !conf.offHeapLimitEnabled) {
      logWarning("ShuffleCleanupManager disabled - off-heap memory limits are disabled. " +
        "Set spark.cudf.memory.host.offHeapLimit.enabled=true to use skipMerge feature.")
    }

    ucxReclaimListener = UcxShuffleReclaimDriver.start(sc, conf, sparkConf).orNull

    if (GpuShuffleEnv.isRapidsShuffleAvailable(conf)) {
      GpuShuffleEnv.initShuffleManager()
    }
    org.apache.spark.sql.rapids.shims.PipelinedShuffleShims.initPipelinedShuffleManagerIfNeeded()
    if (sparkConf.contains("spark.shuffle.manager.incremental")) {
      val driverInitThread = new Thread("rapids-pipelined-shuffle-driver-eager-init") {
        override def run(): Unit = {
          var attempts = 0
          var done = false
          while (!done && attempts < 300) {
            if (org.apache.spark.sql.rapids.shims.PipelinedShuffleShims
                .isPipelinedShuffleManagerReady()) {
              org.apache.spark.sql.rapids.shims.PipelinedShuffleShims
                .initPipelinedShuffleManagerIfNeeded()
              done = true
            } else {
              attempts += 1
              Thread.sleep(10L)
            }
          }
        }
      }
      driverInitThread.setDaemon(true)
      driverInitThread.start()
    }
    if (conf.isSqlEnabled && conf.isSqlExecuteOnGPU) {
      val overridesWarmup = new Thread("rapids-driver-overrides-warmup") {
        override def run(): Unit = {
          try {
            val shims = com.nvidia.spark.rapids.shims.SparkShimImpl
            val _ = shims.getExprs.size
            val _ = shims.getExecs.size
            val _ = GpuOverrides.commonExpressions.size
            val _ = GpuOverrides.expressions.size
            val _ = GpuOverrides.execs.size
            val _ = ParquetFooterStatsRule.getClass
            ParquetFooterStatsRule.warmupDriver()
            val _ = Class.forName(
              "org.apache.spark.sql.execution.exchange.RapidsPipelinedExchangeUtils$")
            val _ = Class.forName(
              "org.apache.spark.sql.execution.exchange.FuseScalarAggregates$")
            val _ = Class.forName(
              "org.apache.spark.sql.execution.exchange.IntegralAccumulation$")
            val _ = Class.forName(
              "org.apache.spark.sql.execution.exchange.FoldCorrelatedThresholdWindow$")
            val _ = Class.forName(
              "org.apache.spark.sql.execution.exchange.BroadcastKeyDomain$")
            val _ = Class.forName(
              "org.apache.spark.sql.execution.exchange.StreamingStageGroupPlanning$")
            val _ = Class.forName(
              "com.nvidia.spark.rapids.parquet.GpuParquetScan$")
            val _ = Class.forName(
              "com.nvidia.spark.rapids.parquet.FilterToAstConverter$")
            val _ = Class.forName(
              "org.apache.spark.sql.rapids.GpuFileSourceScanExec$")
            val _ = Class.forName(
              "com.nvidia.spark.rapids.ScanSplitHeuristic$")
            val _ = Class.forName(
              "com.nvidia.spark.rapids.ExactReduction$")
            val parser = new org.apache.spark.sql.execution.SparkSqlParser()
            val _ = parser.parsePlan(
              "WITH c AS (SELECT k, SUM(v) AS s FROM t WHERE d <= 10 GROUP BY k) " +
              "SELECT c.k, AVG(c.s), COUNT(1) FROM c WHERE c.s > (SELECT AVG(s) FROM c) " +
              "GROUP BY c.k ORDER BY c.k LIMIT 10")
            com.nvidia.spark.rapids.shims.SparkShimImpl.warmupDriverOverrides()
            var envTries = 0
            while (org.apache.spark.SparkEnv.get == null && envTries < 100) {
              Thread.sleep(10L)
              envTries += 1
            }
            ExactReduction.warmupShuffleManager()
          } catch {
            case scala.util.control.NonFatal(_) =>
          }
        }
      }
      overridesWarmup.setDaemon(true)
      overridesWarmup.start()
    }
    // Use isRapidsShuffleConfigured (SparkConf-only, no SparkEnv dependency) to gate
    // heartbeat manager creation. On Spark 4.x, DriverPlugin.init is called before SparkEnv
    // is fully initialized, causing isRapidsShuffleAvailable to return false and leaving
    // rapidsShuffleHeartbeatManager null while executors still send RapidsExecutorStartupMsg.
    if (GpuShuffleEnv.isRapidsShuffleConfigured(sparkConf) &&
        GpuShuffleEnv.isUCXShuffleAndEarlyStart(conf)) {
      rapidsShuffleHeartbeatManager =
        new RapidsShuffleHeartbeatManager(
          conf.shuffleTransportEarlyStartHeartbeatInterval,
          conf.shuffleTransportEarlyStartHeartbeatTimeout)
    }

    FileCacheLocalityManager.init(sc)
    historyMetricsSparkContext = sc
    historyMetricsConfiguration =
      new HashMap[String, String](sparkConf.getAll.toMap.asJava)
    historyMetricsProviderName = conf.historyMetricsProvider
    logInfo(s"History metrics: requested=$historyMetricsProviderName, " +
      "activation deferred until Spark assigns the application ID")
    HistoryHeuristics.start(sc, conf)

    logDebug("Loading extra driver plugins: " +
      s"${extraDriverPlugins.map(_.getClass.getName).mkString(",")}")
    extraDriverPlugins.foreach(_.init(sc, pluginContext))
    TrampolineUtil.postEvent(sc, buildInfoEvent)
    conf.rapidsConfMap
  }

  override def registerMetrics(appId: String, pluginContext: PluginContext): Unit = {
    val sc = historyMetricsSparkContext
    if (sc != null) {
      try {
        val producerVersion =
          buildInfoEvent.sparkRapidsBuildInfo.getOrElse("version", "UNKNOWN")
        historyMetricsManager.initialize(
          historyMetricsConfiguration,
          appId,
          sc.applicationAttemptId.orNull,
          producerVersion,
          historyMetricsProviderName,
          HistoryHeuristics.catalog)
      } catch {
        case failure if HistoryMetricsManager.isContained(failure) =>
          logError("History metrics activation failed; history-backed heuristics remain disabled",
            failure)
      } finally {
        HistoryHeuristics.activate()
        historyMetricsConfiguration = null
        historyMetricsProviderName = null
      }
    }
    extraDriverPlugins.foreach(_.registerMetrics(appId, pluginContext))
  }

  override def shutdown(): Unit = {
    val sc = historyMetricsSparkContext
    historyMetricsSparkContext = null
    historyMetricsConfiguration = null
    historyMetricsProviderName = null
    RapidsPluginUtils.safeShutdown(
      extraDriverPlugins.map(plugin => () => plugin.shutdown()) ++
        Seq(
          () => historyMetricsManager.shutdown(() => {
            // Spark 4 shuts plugins down before draining the listener bus. Allow pending
            // callbacks to record observations before removing and closing the history store.
            Option(sc).foreach(TrampolineUtil.waitForListenerEvents(_,
              HistoryMetricsManager.LISTENER_SHUTDOWN_TIMEOUT.toMillis))
          }),
          // After the drain above, so pending executions still record.
          () => HistoryHeuristics.stop(),
          () => GpuBroadcastExchangeExecBase.clearDimensions(),
          () => ParquetFooterStatsRule.clearCaches(),
          () => GpuFileSourceScanExec.clearReaderConfs(),
          () => FileCacheLocalityManager.shutdown(),
          // Shutdown listener first to trigger cleanup for any remaining jobs
          () => Option(shuffleCleanupListener).foreach(_.shutdown()),
          () => Option(ucxReclaimListener).foreach(_.shutdown()),
          () => ShuffleCleanupManager.shutdown(),
          () => GpuShuffleRegistry.shutdown()))
  }
}

/**
 * This class wraps an nvtx range, and a call to `removeTaskMetrics` to ensure
 * we don't leak metrics for this task.
 *
 * We store the object in concurrent map where the key is the executor task thread.
 * It is `AutoCloseable`, so the caller must close it on task success or failure.
 */
case class ActiveTaskMetrics(
    stageId: Int,
    taskAttemptId: Long,
    attemptNumber: Int) extends AutoCloseable {
  private var nvtx = new NvtxRange(
    s"Stage $stageId Task $taskAttemptId-$attemptNumber", NvtxColor.DARK_GREEN)
  private var closed = false
  override def close(): Unit = {
    if (!closed) {
      closed = true
      RmmSpark.removeTaskMetrics(taskAttemptId)
      if (nvtx != null) {
        nvtx.close()
        nvtx = null
      }
    }
  }
}

/**
 * The Spark executor plugin provided by the RAPIDS Spark plugin.
 */
class RapidsExecutorPlugin extends ExecutorPlugin with Logging {
  var rapidsShuffleHeartbeatEndpoint: RapidsShuffleHeartbeatEndpoint = null
  var shuffleCleanupEndpoint: ShuffleCleanupEndpoint = null
  var ucxReclaimEndpoint: ShuffleCleanupEndpoint = null
  private lazy val extraExecutorPlugins =
    RapidsPluginUtils.extraPlugins.map(_.executorPlugin()).filterNot(_ == null)

  private val activeTaskInfo = new ConcurrentHashMap[Thread, ActiveTaskMetrics]()

  private var isAsyncProfilerEnabled = false

  override def init(
      pluginContext: PluginContext,
      extraConf: java.util.Map[String, String]): Unit = {
    try {
      // if configured, re-register checking leaks hook.
      reRegisterCheckLeakHook()

      val sparkConf = pluginContext.conf()
      val numCores = RapidsPluginUtils.estimateCoresOnExec(sparkConf)
      val conf = new RapidsConf(extraConf.asScala.toMap)

      isAsyncProfilerEnabled = conf.asyncProfilerPathPrefix.nonEmpty

      ProfilerOnExecutor.init(pluginContext, conf)
      if (isAsyncProfilerEnabled) {
        val schedulerMode = sparkConf.get("spark.scheduler.mode", "FIFO")
        if (!schedulerMode.equalsIgnoreCase("FIFO")) {
          logWarning(s"Async profiler is enabled but spark.scheduler.mode is set to " +
            s"'$schedulerMode'. It's recommended to use FIFO scheduler mode when async " +
            "profiler is enabled for better profiling accuracy.")
        }
        AsyncProfilerOnExecutor.init(pluginContext, conf)
      }

      // Fail if there are multiple plugin jars in the classpath.
      RapidsPluginUtils.detectMultipleJars(conf)

      // Compare if the cudf version mentioned in the classpath is equal to the version which
      // plugin expects. If there is a version mismatch, throw error. This check can be disabled
      // by setting this config spark.cudf.cudfVersionOverride=true
      checkCudfVersion(conf)
      checkJniConstants()

      // Validate driver and executor time zone are same if the driver time zone is supported by
      // the plugin.
      val driverTimezone = conf.driverTimeZone match {
        case Some(value) => ZoneId.of(value)
        case None => throw new RuntimeException(s"Driver time zone cannot be determined.")
      }
      val executorTimezone = ZoneId.systemDefault()
      if (executorTimezone.normalized() != driverTimezone.normalized()) {
        throw new RuntimeException(s" Driver and executor timezone mismatch. " +
          s"Driver timezone is $driverTimezone and executor timezone is " +
          s"$executorTimezone. Set executor timezone to $driverTimezone.")
      }

      // Initialize timezone database cache asynchronously on executor startup
      GpuTimeZoneDB.cacheDatabaseAsync()

      GpuCoreDumpHandler.executorInit(conf, pluginContext)

      // we rely on the Rapids Plugin being run with 1 GPU per executor so we can initialize
      // on executor startup.
      if (!GpuDeviceManager.rmmTaskInitEnabled) {
        logInfo("Initializing memory from Executor Plugin")
        GpuDeviceManager.initializeGpuAndMemory(pluginContext.resources().asScala.toMap, conf,
          numCores)
        if (conf.isSqlEnabled && conf.isSqlExecuteOnGPU) {
          val _ = ExactReduction.kernel
          parquet.PackedPages.warmup()
          try {
            parquet.PackedPages.warmupDevice()
            ExactReduction.kernel.foreach { k =>
              Arm.withResource(ai.rapids.cudf.DeviceMemoryBuffer.allocate(262144L)) { scr =>
                Arm.withResource(ai.rapids.cudf.ColumnVector.fromDoubles(1.0, 2.0)) { dcol =>
                  Arm.withResource(ai.rapids.cudf.ColumnVector.fromInts(1, 2)) { icol =>
                    Arm.withResource(ai.rapids.cudf.ColumnVector.fromStrings("A", "B")) { scol =>
                      val stream = ai.rapids.cudf.Cuda.DEFAULT_STREAM.getStream
                      val bounds = Array(icol.getData.getAddress, 0L, 4L, 1L, 2L)
                      k.filterRanges(stream, 2, bounds, scr.getAddress)
                      k.filterPredicateTree(stream, 2, bounds, scr.getAddress)
                      val _ = k.reduceMasked(
                        stream,
                        scr.getAddress, scr.getLength, 2, 0L,
                        Array(scol.getOffsets.getAddress), Array(scol.getData.getAddress),
                        Array(dcol.getData.getAddress), Array(1.0),
                        Array(0, 100, -3), Array(0, 3))
                      val _ = k.reduceGeneralMasked(
                        stream,
                        scr.getAddress, scr.getLength, 2, 0L,
                        Array(0, 1),
                        Array(scol.getOffsets.getAddress, icol.getData.getAddress),
                        Array(scol.getData.getAddress, 0L),
                        Array(dcol.getData.getAddress), Array(1.0),
                        Array(0, 100, -3), Array(0, 3))
                      Arm.withResource(ai.rapids.cudf.ColumnVector.fromLongs(1L, 2L)) { lcol =>
                        val _ = k.runs(
                          stream, scr.getAddress, 2,
                          lcol.getData.getAddress, dcol.getData.getAddress, 0L, 0L)
                        val _ = k.runs2(
                          stream, scr.getAddress, 2,
                          lcol.getData.getAddress, lcol.getData.getAddress,
                          dcol.getData.getAddress, 0L, 0L)
                      }
                    }
                  }
                }
              }
            }
            Arm.withResource(ai.rapids.cudf.ColumnVector.fromInts(1, 2)) { cv =>
              Arm.withResource(ai.rapids.cudf.ColumnVector.fromDoubles(1.0, 2.0)) { dv =>
                Arm.withResource(dv.mul(dv)) { _ => }
              }
              Arm.withResource(new ai.rapids.cudf.Table(cv)) { tbl =>
                Arm.withResource(tbl.groupBy(0).aggregate(
                  ai.rapids.cudf.GroupByAggregation.sum().onColumn(0))) { _ => }
                Arm.withResource(tbl.orderBy(ai.rapids.cudf.OrderByArg.asc(0))) { _ => }
                Arm.withResource(new ai.rapids.cudf.HashJoin(tbl, false)) { hj =>
                  Arm.withResource(tbl.innerJoinGatherMaps(hj)) { _ => }
                }
              }
              Arm.withResource(
                ai.rapids.cudf.ColumnVector.fromDecimals(
                  java.math.BigDecimal.valueOf(123, 2),
                  java.math.BigDecimal.valueOf(456, 2))) { decVec =>
                Arm.withResource(
                  com.nvidia.spark.rapids.shims.DecimalMultiply128(decVec, decVec, -2)) { _ => }
              }
            }
            if (pluginContext.executorID() != "driver") {
              GpuDeviceManager.initializeKvikio(conf)
              if (numCores > 0) {
                parquet.HybridScanPipeline.init(numCores)
              }
              ExactReduction.warmupDevice()
              ExactReduction.warmupShuffleManager()
              val warmClasses = Array(
                "com.nvidia.spark.rapids.parquet.GpuParquetMultiFilePartitionReaderFactory",
                "com.nvidia.spark.rapids.parquet.HybridScanMultithreadedParquetPartitionReader",
                "com.nvidia.spark.rapids.GpuDataSourceRDD",
                "com.nvidia.spark.rapids.GpuDataSourceRDDPartition",
                "com.nvidia.spark.rapids.GpuTieredProject",
                "com.nvidia.spark.rapids.GpuBoundReference",
                "com.nvidia.spark.rapids.GpuLiteral",
                "com.nvidia.spark.rapids.GpuCast",
                "com.nvidia.spark.rapids.GpuAlias",
                "com.nvidia.spark.rapids.GpuNativeExpression",
                "com.nvidia.spark.rapids.MultiplyNativeOp$",
                "com.nvidia.spark.rapids.DecimalMultiplyNativeOp$",
                "com.nvidia.spark.rapids.RoundNativeOp",
                "com.nvidia.spark.rapids.LocalGpuMetric",
                "com.nvidia.spark.rapids.NoopMetric$",
                "org.apache.spark.sql.rapids.GpuMultiply",
                "org.apache.spark.sql.rapids.GpuAdd",
                "org.apache.spark.sql.rapids.GpuSubtract",
                "org.apache.spark.sql.rapids.GpuAnd",
                "org.apache.spark.sql.rapids.GpuOr",
                "com.nvidia.spark.rapids.GpuIsNotNull",
                "org.apache.spark.sql.rapids.GpuEqualTo",
                "org.apache.spark.sql.rapids.GpuLessThan",
                "org.apache.spark.sql.rapids.GpuLessThanOrEqual",
                "org.apache.spark.sql.rapids.GpuGreaterThan",
                "org.apache.spark.sql.rapids.GpuGreaterThanOrEqual",
                "org.apache.spark.sql.rapids.GpuAbs",
                "org.apache.spark.sql.rapids.GpuIf",
                "org.apache.spark.sql.rapids.aggregate.GpuAggregateExpression",
                "org.apache.spark.sql.rapids.aggregate.GpuBasicSum",
                "org.apache.spark.sql.rapids.aggregate.GpuCount",
                "org.apache.spark.sql.catalyst.expressions.AttributeReference",
                "org.apache.spark.sql.catalyst.expressions.ExprId",
                "org.apache.spark.sql.execution.datasources.FilePartition",
                "org.apache.spark.sql.execution.datasources.PartitionedFile",
                "org.apache.spark.sql.types.StructType",
                "org.apache.spark.sql.types.StructField",
                "com.nvidia.spark.rapids.GpuProjectExec",
                "com.nvidia.spark.rapids.GpuFilterExec",
                "com.nvidia.spark.rapids.GpuFilterProjectExec",
                "com.nvidia.spark.rapids.GpuCoalesceBatches",
                "com.nvidia.spark.rapids.TargetSize",
                "com.nvidia.spark.rapids.GpuHashAggregateExec",
                "com.nvidia.spark.rapids.AggregateModeInfo",
                "com.nvidia.spark.rapids.DynamicGpuPartialAggregateIterator",
                "com.nvidia.spark.rapids.GpuMergeAggregateIterator",
                "com.nvidia.spark.rapids.GpuSortExec",
                "com.nvidia.spark.rapids.OutOfCoreSort$",
                "com.nvidia.spark.rapids.GpuTopN",
                "com.nvidia.spark.rapids.GpuShuffledSymmetricHashJoin",
                "com.nvidia.spark.rapids.GpuShuffledHashJoinExec",
                "com.nvidia.spark.rapids.GpuExpandExec",
                "com.nvidia.spark.rapids.GpuWindowExec",
                "com.nvidia.spark.rapids.parquet.HybridScanContext",
                "com.nvidia.spark.rapids.parquet.ParquetScanFilters",
                "com.nvidia.spark.rapids.parquet.GpuParquetFileFilterHandler$",
                "org.apache.spark.sql.rapids.execution.GpuBroadcastExchangeExecBase",
                "org.apache.spark.sql.rapids.execution.GpuBroadcastHashJoinExec",
                "org.apache.spark.sql.rapids.execution.SerializeConcatHostBuffersDeserializeBatch",
                "org.apache.spark.sql.rapids.execution.GpuShuffleExchangeExecBase",
                "org.apache.spark.sql.rapids.shims.StreamingStageGroupRDD",
                "org.apache.spark.sql.execution.joins.UnsafeHashedRelation")
              val cl = getClass.getClassLoader
              var wcIdx = 0
              while (wcIdx < warmClasses.length) {
                try {
                  val c = Class.forName(warmClasses(wcIdx), true, cl)
                  val _ = java.io.ObjectStreamClass.lookupAny(c)
                } catch {
                  case _: Throwable =>
                }
                wcIdx += 1
              }
              try {
                val origin = org.apache.spark.sql.catalyst.trees.Origin()
                val sampleAttr = org.apache.spark.sql.catalyst.expressions.AttributeReference(
                  "w", org.apache.spark.sql.types.DoubleType, nullable = true)()
                val sampleLit = GpuLiteral(1.0, org.apache.spark.sql.types.DoubleType)
                val sampleSub = org.apache.spark.sql.rapids.GpuSubtract(
                  sampleLit, sampleAttr, failOnError = false)(origin)
                val sampleMul = GpuNativeExpression(
                  org.apache.spark.sql.rapids.GpuMultiply(
                    sampleAttr, sampleSub, failOnError = false)(origin),
                  MultiplyNativeOp)
                val sampleCast = GpuCast(
                  sampleMul, org.apache.spark.sql.types.IntegerType)(origin)
                val samplePred = org.apache.spark.sql.rapids.GpuAnd(
                  GpuIsNotNull(sampleAttr),
                  org.apache.spark.sql.rapids.GpuLessThanOrEqual(sampleAttr, sampleLit))
                val sampleAgg = org.apache.spark.sql.rapids.aggregate.GpuAggregateExpression(
                  org.apache.spark.sql.rapids.aggregate.GpuBasicSum(
                    sampleMul, org.apache.spark.sql.types.DoubleType, true),
                  org.apache.spark.sql.catalyst.expressions.aggregate.Partial,
                  isDistinct = false,
                  filter = None,
                  resultId = org.apache.spark.sql.catalyst.expressions.NamedExpression.newExprId)
                val sampleCnt = org.apache.spark.sql.rapids.aggregate.GpuAggregateExpression(
                  org.apache.spark.sql.rapids.aggregate.GpuCount(Seq(sampleAttr)),
                  org.apache.spark.sql.catalyst.expressions.aggregate.Partial,
                  isDistinct = false,
                  filter = None,
                  resultId = org.apache.spark.sql.catalyst.expressions.NamedExpression.newExprId)
                val sampleProj = GpuBindReferences.bindGpuReferencesTieredNoMetrics(
                  Seq(sampleAttr, sampleLit, sampleCast, samplePred),
                  Seq(sampleAttr),
                  new org.apache.spark.sql.internal.SQLConf)
                val samplePayload: Array[AnyRef] = Array(
                  sampleProj,
                  sampleAgg,
                  sampleCnt,
                  new LocalGpuMetric,
                  NoopMetric,
                  List(sampleAttr, sampleLit),
                  Vector(sampleCast, samplePred),
                  Map("a" -> NoopMetric, "b" -> new LocalGpuMetric),
                  Set(1, 2, 3),
                  (sampleAttr, sampleLit, samplePred))
                val bos = new java.io.ByteArrayOutputStream(8192)
                Arm.withResource(new java.io.ObjectOutputStream(bos)) { oos =>
                  oos.writeObject(samplePayload)
                }
                Arm.withResource(
                  new java.io.ObjectInputStream(
                    new java.io.ByteArrayInputStream(bos.toByteArray))) { ois =>
                  val _ = ois.readObject()
                }
                val _ = org.apache.spark.sql.catalyst.expressions.codegen.GenerateUnsafeProjection
                  .generate(Seq(org.apache.spark.sql.catalyst.expressions.BoundReference(
                    0, org.apache.spark.sql.types.LongType, nullable = true)))
              } catch {
                case _: Throwable =>
              }
              Arm.withResource(ai.rapids.cudf.ColumnVector.fromLongs(1L, 2L)) { lcol =>
                Arm.withResource(ai.rapids.cudf.ColumnVector.fromStrings("a", "b")) { scol =>
                  Arm.withResource(new ai.rapids.cudf.Table(lcol, scol)) { wTbl =>
                    val tmpFile = java.nio.file.Files.createTempFile("rapids-pq-warm-", ".parquet")
                    try {
                      val pOpts = ai.rapids.cudf.ParquetWriterOptions.builder()
                        .withCompressionType(ai.rapids.cudf.CompressionType.SNAPPY)
                        .build()
                      Arm.withResource(
                        ai.rapids.cudf.Table.writeParquetChunked(pOpts, tmpFile.toFile)) {
                        writer => writer.write(wTbl)
                      }
                      val rOpts = ai.rapids.cudf.ParquetOptions.builder().build()
                      Arm.withResource(
                        ai.rapids.cudf.Table.readParquet(rOpts, tmpFile.toFile)) { _ => }
                      val rawBytes = java.nio.file.Files.readAllBytes(tmpFile)
                      Arm.withResource(
                        ai.rapids.cudf.HostMemoryBuffer.allocate(rawBytes.length, false)) {
                        hmb =>
                          hmb.setBytes(0L, rawBytes, 0, rawBytes.length)
                          Arm.withResource(
                            ai.rapids.cudf.Table.readParquet(rOpts, hmb, 0L, rawBytes.length)) {
                            _ =>
                          }
                          val footerLen = java.nio.ByteBuffer
                            .wrap(rawBytes, rawBytes.length - 8, 4)
                            .order(java.nio.ByteOrder.LITTLE_ENDIAN)
                            .getInt
                          if (footerLen > 0 && footerLen + 8 <= rawBytes.length) {
                            val footerOff = rawBytes.length - 8 - footerLen
                            Arm.withResource(hmb.slice(footerOff, footerLen)) { fSlice =>
                              Arm.withResource(
                                new ai.rapids.cudf.HybridScanReader(fSlice, rOpts)) { hsr =>
                                val _ = hsr.allRowGroups()
                              }
                            }
                          }
                      }
                      val hConf = new org.apache.hadoop.conf.Configuration()
                      val _ = org.apache.hadoop.fs.FileSystem.getLocal(hConf)
                      Arm.withResource(org.apache.parquet.hadoop.ParquetFileReader.open(
                        org.apache.parquet.hadoop.util.HadoopInputFile.fromPath(
                          new org.apache.hadoop.fs.Path(tmpFile.toUri), hConf))) { _ => }
                    } finally {
                      java.nio.file.Files.deleteIfExists(tmpFile)
                    }
                    try {
                      val hpMethod = Class.forName(
                        "com.nvidia.spark.rapids.jni.NativePipelineOps")
                        .getMethod("hashPartition",
                          classOf[ai.rapids.cudf.Table],
                          classOf[Array[Int]],
                          classOf[Array[Int]])
                      Arm.withResource(
                        hpMethod.invoke(null, wTbl, Array(0), new Array[Int](5))
                          .asInstanceOf[ai.rapids.cudf.ColumnVector]) { _ => }
                    } catch {
                      case _: ClassNotFoundException | _: NoSuchMethodException =>
                    }
                    Arm.withResource(wTbl.contiguousSplit(1)) { cts =>
                      val origBuf = cts(0).getBuffer
                      val origLen = origBuf.getLength
                      origBuf.incRefCount()
                      val lz4Comp = new ai.rapids.cudf.nvcomp.BatchedLZ4Compressor(65536L, 1L << 20)
                      Arm.withResource(lz4Comp.compress(
                        Array[ai.rapids.cudf.BaseDeviceMemoryBuffer](origBuf),
                        ai.rapids.cudf.Cuda.DEFAULT_STREAM)) { compBufs =>
                        compBufs(0).incRefCount()
                        Arm.withResource(ai.rapids.cudf.DeviceMemoryBuffer.allocate(origLen)) {
                          outBuf =>
                            ai.rapids.cudf.nvcomp.BatchedLZ4Decompressor.decompressAsync(
                              65536L,
                              Array[ai.rapids.cudf.BaseDeviceMemoryBuffer](compBufs(0)),
                              Array[ai.rapids.cudf.BaseDeviceMemoryBuffer](outBuf),
                              ai.rapids.cudf.Cuda.DEFAULT_STREAM)
                        }
                      }
                    }
                    val warmTypes = Array[org.apache.spark.sql.types.DataType](
                      org.apache.spark.sql.types.LongType,
                      org.apache.spark.sql.types.StringType)
                    Arm.withResource(GpuColumnVector.from(wTbl, warmTypes)) { wBatch =>
                      val sb = new org.apache.spark.sql.rapids.execution
                        .SerializeBatchDeserializeHostBuffer(wBatch)
                      Arm.withResource(sb) { _ => }
                    }
                  }
                }
              }
            }
            ai.rapids.cudf.Cuda.DEFAULT_STREAM.sync()
          } catch {
            case scala.util.control.NonFatal(_) =>
          }
        }
        if (GpuShuffleEnv.isRapidsShuffleAvailable(conf)) {
          GpuShuffleEnv.initShuffleManager()
        }
        if (sparkConf.contains("spark.shuffle.manager.incremental")) {
          val capturedEnv = org.apache.spark.SparkEnv.get
          val initThread = new Thread("rapids-pipelined-shuffle-eager-init") {
            override def run(): Unit = {
              if (capturedEnv != null && org.apache.spark.SparkEnv.get == null) {
                org.apache.spark.SparkEnv.set(capturedEnv)
              }
              GpuDeviceManager.getDeviceId().foreach(ai.rapids.cudf.Cuda.setDevice)
              var attempts = 0
              var done = false
              while (!done && attempts < 1200) {
                if (org.apache.spark.sql.rapids.shims.PipelinedShuffleShims
                    .isPipelinedShuffleManagerReady()) {
                  org.apache.spark.sql.rapids.shims.PipelinedShuffleShims
                    .initPipelinedShuffleManagerIfNeeded()
                  done = true
                } else {
                  attempts += 1
                  Thread.sleep(5L)
                }
              }
            }
          }
          initThread.setDaemon(true)
          initThread.start()
        }
        // Mirror the driver-side fix: use isRapidsShuffleConfigured (SparkConf-only) so
        // heartbeat endpoint creation does not depend on SparkEnv being initialized.
        if (GpuShuffleEnv.isRapidsShuffleConfigured(sparkConf) &&
            GpuShuffleEnv.isUCXShuffleAndEarlyStart(conf)) {
          logInfo("Initializing shuffle manager heartbeats")
          rapidsShuffleHeartbeatEndpoint = new RapidsShuffleHeartbeatEndpoint(pluginContext, conf)
          rapidsShuffleHeartbeatEndpoint.registerShuffleHeartbeat()
        }
        ucxReclaimEndpoint = UcxShuffleReclaimExecutor.start(pluginContext, conf, sparkConf).orNull
        if (GpuShuffleEnv.isRapidsShuffleAvailable(conf)) {
          // Initialize ShuffleCleanupEndpoint for MULTITHREADED mode when
          // MultithreadedShuffleBufferCatalog is enabled (skipMerge=true, ESS disabled,
          // off-heap limits on). Uses same condition as GpuShuffleEnv.init.
          if (conf.isMultiThreadedShuffleManagerMode && conf.isMultithreadedShuffleSkipMergeEnabled
              && !GpuShuffleEnv.isExternalShuffleEnabled && conf.offHeapLimitEnabled) {
            logInfo("Initializing shuffle cleanup endpoint for MULTITHREADED mode")
            shuffleCleanupEndpoint = new ShuffleCleanupEndpoint(pluginContext)
            shuffleCleanupEndpoint.start()
          } else if (conf.isMultiThreadedShuffleManagerMode &&
              conf.isMultithreadedShuffleSkipMergeEnabled &&
              GpuShuffleEnv.isExternalShuffleEnabled) {
            logWarning("ShuffleCleanupEndpoint disabled - ESS is enabled")
          } else if (conf.isMultiThreadedShuffleManagerMode &&
              conf.isMultithreadedShuffleSkipMergeEnabled && !conf.offHeapLimitEnabled) {
            logWarning("ShuffleCleanupEndpoint disabled - off-heap memory limits are disabled")
          }
        }
      }

      // Checks if the current GPU architecture is supported by the
      // spark-rapids-jni and cuDF libraries.
      // Note: We allow this check to be skipped for off-chance cases.
      if (!conf.skipGpuArchCheck && conf.isSqlExecuteOnGPU) {
        RapidsPluginUtils.validateGpuArchitecture()
      }

      logDebug("Loading extra executor plugins: " +
        s"${extraExecutorPlugins.map(_.getClass.getName).mkString(",")}")
      extraExecutorPlugins.foreach(_.init(pluginContext, extraConf))
      val effectiveMaxConcurrentGpuTasks = if (conf.maxConcurrentGpuTasks > 0) {
        conf.maxConcurrentGpuTasks.intValue()
      } else if (sparkConf.contains("spark.shuffle.manager.incremental")) {
        // Pipelined shuffle executors configure high `spark.executor.cores` (e.g. 64) to
        // co-schedule concurrent producer and consumer stages. Bound dynamic GPU semaphore
        // expansion to 6 tasks per GPU so multi-stage pipelines saturate Blackwell SMs
        // while keeping large OutOfCoreSort/Window partitions (`q18`/`q21`) within VRAM.
        math.max(4, math.min(6, conf.concurrentGpuTasks.map(_.intValue() * 2).getOrElse(6)))
      } else {
        conf.maxConcurrentGpuTasks.intValue()
      }
      GpuSemaphore.initialize(effectiveMaxConcurrentGpuTasks)
      FileCache.init(pluginContext)
      TrafficController.initialize(conf)
    } catch {
      // Exceptions in executor plugin can cause a single thread to die but the executor process
      // sticks around without any useful info until it hearbeat times out. Print what happened
      // and exit immediately.
      case e: CudaException =>
        logError("Exception in the executor plugin, shutting down!", e)
        RapidsExecutorPlugin.logGpuDebugInfoAndExit(systemExitCode = 1)
      case e: Throwable =>
        logError("Exception in the executor plugin, shutting down!", e)
        RapidsExecutorPlugin.exitWithHaltOnTimeout(1)
    }
  }

  /**
   * Re-register leaks checking hook if configured.
   */
  private def reRegisterCheckLeakHook(): Unit = {
    // DEFAULT_SHUTDOWN_THREAD in MemoryCleaner is responsible to check the leaks at shutdown time,
    // it expects all other hooks are done before the checking
    // as other hooks will close some resources.

    if (MemoryCleaner.configuredDefaultShutdownHook) {
      // Shutdown hooks are executed concurrently in JVM, and there is no execution order guarantee.
      // See the doc of `Runtime.addShutdownHook`.
      // Here we should wait Spark hooks to be done, or a false leak will be detected.
      // See issue: https://github.com/NVIDIA/spark-rapids/issues/5854
      //
      // Here use `Spark ShutdownHookManager` to manage hooks with priority.
      // 20 priority is small enough, will run after Spark hooks.
      TrampolineUtil.addShutdownHook(20, MemoryCleaner.removeDefaultShutdownHook())
    }
  }

  private def checkCudfVersion(conf: RapidsConf): Unit = {
    try {
      val expectedCudfVersion = buildInfoEvent.sparkRapidsBuildInfo.getOrElse("cudf_version",
        throw CudfVersionMismatchException("Could not find cudf version in " +
            RapidsPluginUtils.PLUGIN_PROPS_FILENAME))

      val cudfVersion = buildInfoEvent.cudfBuildInfo.getOrElse("version",
        throw CudfVersionMismatchException("Could not find cudf version in " +
            RapidsPluginUtils.CUDF_PROPS_FILENAME))

      // compare cudf version in the classpath with the cudf version expected by plugin
      if (!RapidsExecutorPlugin.cudfVersionSatisfied(expectedCudfVersion, cudfVersion)) {
        throw CudfVersionMismatchException(s"Found cudf version $cudfVersion, RAPIDS Accelerator " +
            s"expects $expectedCudfVersion")
      }
    } catch {
      case x: PluginException if conf.cudfVersionOverride =>
        logWarning(s"Ignoring error due to ${RapidsConf.CUDF_VERSION_OVERRIDE.key}=true: " +
            s"${x.getMessage}")
    }
  }

  private def checkJniConstants(): Unit = {
    require(XxHash64Utils.MAX_STACK_DEPTH == Hash.MAX_STACK_DEPTH,
      s"XxHash64Utils.MAX_STACK_DEPTH (${XxHash64Utils.MAX_STACK_DEPTH}) != " +
        s"Hash.MAX_STACK_DEPTH (${Hash.MAX_STACK_DEPTH})")
    require(JsonPathParser.MAX_PATH_DEPTH == JSONUtils.MAX_PATH_DEPTH,
      s"JsonPathParser.MAX_PATH_DEPTH (${JsonPathParser.MAX_PATH_DEPTH}) != " +
        s"JSONUtils.MAX_PATH_DEPTH (${JSONUtils.MAX_PATH_DEPTH})")
  }

  override def shutdown(): Unit = {
    RapidsPluginUtils.safeShutdown(
      Seq(
        () => GpuTimeZoneDB.shutdown(),
        () => GpuSemaphore.shutdown(),
        () => PythonWorkerSemaphore.shutdown(),
        () => parquet.DimensionCache.shutdown(),
        () => parquet.PackedPages.shutdown(),
        () => HybridScanPipeline.shutdown(),
        // Closed before the device teardown, so no reclaim starts during it, and the one in
        // flight stops at its next free, which close() waits for.
        () => Option(ucxReclaimEndpoint).foreach(_.close()),
        () => org.apache.spark.sql.rapids.shims.PipelinedShuffleShims
          .stopPipelinedShuffleManagerIfNeeded(),
        () => GpuDeviceManager.shutdown(),
        () => ProfilerOnExecutor.shutdown(),
        () => if (isAsyncProfilerEnabled) {
          AsyncProfilerOnExecutor.shutdown()
        },
        () => Option(rapidsShuffleHeartbeatEndpoint).foreach(_.close()),
        () => Option(shuffleCleanupEndpoint).foreach(_.close())) ++
        extraExecutorPlugins.map(plugin => () => plugin.shutdown()) ++
        Seq(
          () => FileCache.shutdown(),
          () => GpuCoreDumpHandler.shutdown(),
          () => TrafficController.shutdown()))
  }

  override def onTaskFailed(failureReason: TaskFailedReason): Unit = {
    def containsCudaFatalException(e: Throwable): Boolean = {
      ExceptionUtils.getThrowableList(e).asScala.exists(e => e.isInstanceOf[CudaFatalException])
    }
    failureReason match {
      case ef: ExceptionFailure =>
        ef.exception match {
          case Some(e) if containsCudaFatalException(e) =>
            logError("Stopping the Executor based on exception being a fatal CUDA error: " +
              s"${ef.toErrorString}")
            RapidsExecutorPlugin.exitOnCudaFatalError(20)
          case Some(_: CudaException) =>
            logDebug(s"Executor onTaskFailed because of a non-fatal CUDA error: " +
              s"${ef.toErrorString}")
          case Some(_: CudfException) =>
            logDebug(s"Executor onTaskFailed because of a CUDF error: ${ef.toErrorString}")
          case _ =>
            logDebug(s"Executor onTaskFailed: ${ef.toErrorString}")
        }
      case other =>
        logDebug(s"Executor onTaskFailed: ${other.toString}")
    }
    extraExecutorPlugins.foreach(_.onTaskFailed(failureReason))
    endTaskNvtx()
  }

  override def onTaskStart(): Unit = {
    val tc = TaskContext.get
    startTaskNvtx(tc)
    // Set the priority for the task as soon as it is launched
    TaskPriority.getTaskPriority(tc.taskAttemptId())
    onTaskCompletion(tc, tc => {
      TaskPriority.taskDone(tc.taskAttemptId())
    })
    extraExecutorPlugins.foreach(_.onTaskStart())
    ProfilerOnExecutor.onTaskStart()
    if (isAsyncProfilerEnabled) {
      AsyncProfilerOnExecutor.onTaskStart()
    }
    // Make sure that the thread/task is registered before we try and block
    // For the task main thread, we want to make sure that it's registered in the OOM state
    // machine throughout the task lifecycle.
    TaskRegistryTracker.registerDedicatedThreadForRetry()
  }

  override def onTaskSucceeded(): Unit = {
    extraExecutorPlugins.foreach(_.onTaskSucceeded())
    endTaskNvtx()
  }

  private def startTaskNvtx(taskCtx: TaskContext): Unit = {
    val stageId = taskCtx.stageId()
    val taskAttemptId = taskCtx.taskAttemptId()
    val attemptNumber = taskCtx.attemptNumber()
    activeTaskInfo.put(
      Thread.currentThread(),
      ActiveTaskMetrics(stageId, taskAttemptId, attemptNumber))
  }

  private def endTaskNvtx(): Unit = {
    val taskInfo = activeTaskInfo.remove(Thread.currentThread())
    if (taskInfo != null) {
      taskInfo.close()
    }
  }
}

object RapidsExecutorPlugin extends Logging {
  private def waitForProcess(cmd: Process, durationMs: Long): Option[Int] = {
    val endTime = System.currentTimeMillis() + durationMs
    do {
      Thread.sleep(10)
      if (!cmd.isAlive()) {
        return Some(cmd.exitValue())
      }
    } while (System.currentTimeMillis() < endTime)
    cmd.destroy()
    None
  }

  private[rapids] def exitOnCudaFatalError(exitCode: Int): Unit = {
    waitForGpuCoreDumpThenExit(
      GpuCoreDumpHandler.waitForDump(timeoutSecs = 60),
      logGpuDebugInfoAndExit(exitCode))
  }

  private[rapids] def waitForGpuCoreDumpThenExit(waitForDump: => Unit, exit: => Unit): Unit = {
    // Clear an interrupt pending on entry so it cannot skip the dump wait or diagnostics.
    var interrupted = Thread.interrupted()
    try {
      waitForDump
    } catch {
      case error: InterruptedException =>
        interrupted = true
        logWarning("Interrupted while waiting for GPU core dump", error)
      case error: Throwable =>
        logWarning("Error while waiting for GPU core dump", error)
    } finally {
      try exit finally if (interrupted) Thread.currentThread().interrupt()
    }
  }

  private[rapids] def logGpuDebugInfoAndExit(systemExitCode: Int): Unit = synchronized {
    try {
      val nvidiaSmiStdout = new StringBuilder
      val nvidiaSmiStderr = new StringBuilder
      val cmd = "nvidia-smi -q".run(
        ProcessLogger(s => nvidiaSmiStdout.append(s + "\n"), s => nvidiaSmiStderr.append(s + "\n")))
      waitForProcess(cmd, 10000) match {
        case Some(exitStatus) =>
          if (exitStatus == 0) {
            logWarning("nvidia-smi:\n" + nvidiaSmiStdout)
          } else {
            logWarning("nvidia-smi failed with: " + nvidiaSmiStdout + nvidiaSmiStderr)
          }
        case None => logWarning("nvidia-smi command timed out")
      }
    } catch {
      case e: Throwable =>
        logWarning("nvidia-smi process failed", e)
    }
    exitWithHaltOnTimeout(systemExitCode)
  }

  /**
   * Calling System.exit will trigger shutdown hooks to run.
   * This code is intended to let them run, but then force
   * kill the process if it takes too long to actually exit.
   * @param exitCode the exit code to use.
   */
  def exitWithHaltOnTimeout(exitCode: Int): Unit = synchronized {
    val sleepTime = 40
    val sleepKill = new java.lang.Thread(() => {
      try {
        logInfo(s"Halting after $sleepTime seconds")
        Thread.sleep(sleepTime * 1000)
        logWarning("Forcing Halt...")
        Runtime.getRuntime.halt(exitCode)
      } catch {
        case _: InterruptedException => //Ignored/expected...
        case e: Exception =>
          logWarning("Exception in the ShutDownHook", e)
      }
    }, "ShutdownHook-sleepKill-" + sleepTime + "s")
    sleepKill.setDaemon(true)
    sleepKill.start()
    System.exit(exitCode)
  }

  /**
   * Return true if the expected cudf version is satisfied by the actual version found.
   * The version is satisfied if the major and minor versions match exactly. If there is a requested
   * patch version then the actual patch version must be greater than or equal.
   * For example, version 7.1 is not satisfied by version 7.2, but version 7.1 is satisfied by
   * version 7.1.1.
   * If the expected cudf version is a specified 'timestamp-seq' one, then it is satisfied by
   * the SNAPSHOT version.
   * For example, version 7.1-yyyymmdd.hhmmss-seq is satisfied by version 7.1-SNAPSHOT.
   */
  def cudfVersionSatisfied(expected: String, actual: String): Boolean = {
    val expHyphen = if (expected.indexOf('-') >= 0) expected.indexOf('-') else expected.length
    val actHyphen = if (actual.indexOf('-') >= 0) actual.indexOf('-') else actual.length
    if (actual.substring(actHyphen) != expected.substring(expHyphen) &&
      !(actual.substring(actHyphen) == "-SNAPSHOT" &&
        expected.substring(expHyphen).matches("-([0-9]{8}).([0-9]{6})-([1-9][0-9]*)"))) {
      return false
    }

    val (expMajorMinor, expPatch) = expected.substring(0, expHyphen).split('.').splitAt(2)
    val (actMajorMinor, actPatch) = actual.substring(0, actHyphen).split('.').splitAt(2)
    actMajorMinor.startsWith(expMajorMinor) && {
      val expPatchInts = expPatch.map(_.toInt)
      val actPatchInts = actPatch.map(v => Try(v.toInt).getOrElse(Int.MinValue))
      val zipped = expPatchInts.zipAll(actPatchInts, 0, 0)
      zipped.forall { case (e, a) => e <= a }
    }
  }
}
