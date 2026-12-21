# Release builds are shrunk by R8. A plugin dependency uses WorkManager, whose Room database is created by
# reflection (WorkDatabase_Impl). Without these rules R8 renames it and the app crashes at start:
# "Failed to create an instance of class androidx.work.impl.WorkDatabase".
-keep class * extends androidx.room.RoomDatabase { <init>(); }
-keep class androidx.work.impl.WorkDatabase_Impl { *; }
