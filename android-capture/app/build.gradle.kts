plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "dev.roomspace.capture"
    compileSdk = 35

    defaultConfig {
        applicationId = "dev.roomspace.capture"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1"
    }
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
