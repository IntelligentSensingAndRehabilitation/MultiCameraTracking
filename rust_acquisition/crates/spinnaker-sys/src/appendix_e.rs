//! The plan's Appendix E checklist: the part of the Spinnaker C API that the
//! acquisition backend is allowed to use.
//!
//! The list exists once, in [`appendix_e_symbols!`]. From it the macro derives
//!
//! * [`APPENDIX_E_SYMBOLS`], the names as strings (for reports and `nm` checks);
//! * a `use crate::<symbol> as _;` per entry, so a symbol missing from the
//!   checked-in bindings is a **compile error** in every build, with or without
//!   the SDK;
//! * under `link-spinnaker`, [`appendix_e_addresses`], which takes the address
//!   of every function. Referencing the addresses makes the linker resolve each
//!   symbol against `libSpinnaker_C.so`; nothing is called.

macro_rules! appendix_e_symbols {
    ($($name:ident),+ $(,)?) => {
        /// Every C symbol of the plan's Appendix E, in the order of the table.
        pub const APPENDIX_E_SYMBOLS: &[&str] = &[$(stringify!($name)),+];

        // Compile-time presence check (resolves names, references no symbol).
        #[allow(unused_imports)]
        const _: () = {
            $(use crate::$name as _;)+
        };

        /// Address of every Appendix E function in the linked `libSpinnaker_C`.
        ///
        /// Only the addresses are taken, so this is safe to call without a
        /// camera or a Spinnaker system. It exists to prove at link time that
        /// the library exports each symbol.
        #[cfg(feature = "link-spinnaker")]
        #[must_use]
        pub fn appendix_e_addresses() -> Vec<(&'static str, usize)> {
            vec![$((stringify!($name), crate::$name as *const () as usize)),+]
        }
    };
}

appendix_e_symbols! {
    // System singleton, version, interface list.
    spinSystemGetInstance,
    spinSystemReleaseInstance,
    spinSystemGetLibraryVersion,
    spinSystemGetInterfaces,
    spinInterfaceListCreateEmpty,
    spinInterfaceListGetSize,
    spinInterfaceListGet,
    spinInterfaceListClear,
    spinInterfaceListDestroy,
    // Camera discovery: always the Ex forms with explicit update flags.
    spinSystemGetCamerasEx,
    spinCameraListCreateEmpty,
    spinCameraListGetSize,
    spinCameraListGet,
    spinCameraListGetBySerial,
    spinCameraListClear,
    spinCameraListDestroy,
    spinInterfaceUpdateCameras,
    spinInterfaceGetCamerasEx,
    spinInterfaceIsInUse,
    spinInterfaceRelease,
    spinInterfaceGetTLNodeMap,
    // Camera handles.
    spinCameraIsValid,
    spinCameraInit,
    spinCameraDeInit,
    spinCameraRelease,
    spinCameraIsInitialized,
    spinCameraIsStreaming,
    spinCameraGetNodeMap,
    spinCameraGetTLDeviceNodeMap,
    spinCameraGetTLStreamNodeMap,
    spinCameraBeginAcquisition,
    spinCameraEndAcquisition,
    spinCameraGetNextImageEx,
    // Images.
    spinImageIsIncomplete,
    spinImageGetStatus,
    spinImageGetStatusDescription,
    spinImageGetTimeStamp,
    spinImageGetFrameID,
    spinImageGetData,
    spinImageGetWidth,
    spinImageGetHeight,
    spinImageGetStride,
    spinImageGetBufferSize,
    spinImageGetPixelFormat,
    spinImageChunkDataGetIntValue,
    spinImageRelease,
    // Node maps and nodes.
    spinNodeMapGetNumNodes,
    spinNodeMapGetNodeByIndex,
    spinNodeGetName,
    spinNodeGetType,
    spinNodeMapGetNode,
    spinNodeIsAvailable,
    spinNodeIsReadable,
    spinNodeIsWritable,
    spinNodeIsImplemented,
    spinNodeGetAccessMode,
    // Typed node access.
    spinIntegerGetValue,
    spinIntegerSetValueEx,
    spinIntegerGetMax,
    spinFloatGetValue,
    spinFloatSetValueEx,
    spinBooleanGetValue,
    spinBooleanSetValue,
    spinStringGetValue,
    spinNodeToString,
    spinNodeFromString,
    spinEnumerationGetEntryByName,
    spinEnumerationEntryGetIntValue,
    spinEnumerationSetIntValue,
    spinEnumerationGetCurrentEntry,
    spinEnumerationEntryGetSymbolic,
    spinCommandExecute,
    // Errors (the code always comes from the return value; these fetch text).
    spinErrorGetLastMessage,
    spinErrorGetLast,
    spinErrorGetLastFullMessage,
}
