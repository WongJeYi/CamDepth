plugins {
    alias(libs.plugins.android.application)
}

android {
    ndkVersion="29.0.14206865"
    namespace = "com.example.camdepth"
    compileSdk {
        version = release(36)
    }
    androidResources {
        noCompress.add("dlc")
    }
    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
    }
    defaultConfig {
        applicationId = "com.example.camdepth"
        minSdk = 29
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        externalNativeBuild {
            cmake {
                cppFlags += "-std=c++17"

                // 1. Safely grab the variable and flip Windows slashes to Unix slashes
                val snpeRoot = System.getenv("SNPE_ROOT")?.replace("\\", "/") ?: ""

                // 2. Pass the clean path to CMake
                arguments += "-DSNPE_ROOT=${snpeRoot}"
            }
        }
        ndk {
            abiFilters.add("arm64-v8a")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }
    buildFeatures {
        viewBinding = true
    }

}

dependencies {
    implementation(libs.androidx.navigation.fragment.ktx)
    implementation(libs.androidx.navigation.ui.ktx)
    val camerax_version = "1.4.2" // Stable 2026 version

    // The basic CameraX core library
    implementation("androidx.camera:camera-core:$camerax_version")

    // The Camera2 implementation (required for most devices)
    implementation("androidx.camera:camera-camera2:$camerax_version")

    // Lifecycle library (to bind camera to your Activity)
    implementation("androidx.camera:camera-lifecycle:$camerax_version")

    // View library (for the PreviewView in your XML)
    implementation("androidx.camera:camera-view:$camerax_version")
    implementation("androidx.camera:camera-camera2:1.3.0")
    // Reference the AI libraries from the TOML file
    implementation(libs.onnx.runtime.qnn)
    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.material)
    implementation(libs.androidx.constraintlayout)
    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.junit)
    androidTestImplementation(libs.androidx.espresso.core)
}