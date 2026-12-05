import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// tester signing: android-capture/keystore.properties (git-ignored) points at the release keystore
val keystoreProps = Properties().apply {
    rootProject.file("keystore.properties").takeIf { it.exists() }?.inputStream()?.use { load(it) }
}

android {
    namespace = "dev.roomspace.capture"
    compileSdk = 35

    defaultConfig {
        applicationId = "dev.roomspace.capture"
        minSdk = 26
        targetSdk = 35
        versionCode = 2
        versionName = "0.2"
    }
    signingConfigs {
        if (keystoreProps.isNotEmpty()) {
            create("testers") {
                storeFile = rootProject.file(keystoreProps.getProperty("storeFile"))
                storePassword = keystoreProps.getProperty("storePassword")
                keyAlias = keystoreProps.getProperty("keyAlias")
                keyPassword = keystoreProps.getProperty("keyPassword")
            }
        }
    }
    buildTypes {
        release {
            // R8 off: ARCore/CameraX use reflection and testers need readable crash traces
            isMinifyEnabled = false
            signingConfig = signingConfigs.findByName("testers")
        }
    }
    buildFeatures { buildConfig = true }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}

dependencies {
    val camerax = "1.4.1"
    implementation("androidx.camera:camera-camera2:$camerax")
    implementation("androidx.camera:camera-lifecycle:$camerax")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.ar:core:1.47.0")          // optional pose path (spec §8.2)
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
}