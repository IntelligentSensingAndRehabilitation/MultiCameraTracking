//! [`Sdk`]: the table of `libSpinnaker_C` functions the wrapper calls.
//!
//! Every FFI call of this crate goes through one `Sdk` value, a plain struct
//! of `unsafe extern "C"` function pointers with exactly the signatures of the
//! checked-in bindings (`spinnaker-sys`). That gives three properties:
//!
//! * **The default build contains no FFI call.** Without the `link-spinnaker`
//!   feature there is no table that points into the SDK, so nothing in this
//!   crate can reach it and nothing needs to link against it.
//! * **The wrapper is testable at the C level.** The tests fill a table with
//!   `extern "C"` fakes (via [`sdk_from_module!`](crate::sdk_from_module)) that
//!   count calls and handles; the wrapper code under test is byte-for-byte the
//!   code that runs on the SDK.
//! * **The callable surface is closed.** A function that is not in the table
//!   cannot be called. In particular the non-`Ex` discovery functions
//!   `spinSystemGetCameras` / `spinInterfaceGetCameras`, `spinCommandIsDone`
//!   and all event-registration functions are absent (plan §7.2, Appendix E).
//!
//! The table is the plan's Appendix E list plus three functions the `spin-api`
//! traits need and Appendix E does not name: `spinSystemGetTLNodeMap`
//! (`SpinApi::tl_node_map`), `spinStringSetValueEx` (`CStringPtr.SetValue`) and
//! `spinCameraDiscoverMaxPacketSize` (present only so that the safety policy's
//! denial is the single thing between a caller and the SDK; it is denied in
//! every mode).

use std::os::raw::{c_char, c_uint, c_void};

use spinnaker_sys::{
    bool8_t, spinAccessMode, spinCamera, spinCameraList, spinError, spinImage, spinImageStatus,
    spinInterface, spinInterfaceList, spinLibraryVersion, spinNodeHandle, spinNodeMapHandle,
    spinNodeType, spinPixelFormatEnums, spinSystem,
};

macro_rules! sdk_functions {
    (($d:tt) $( fn $name:ident ( $( $arg:ident : $ty:ty ),* $(,)? ); )+) => {
        /// The `libSpinnaker_C` functions used by the wrapper, as C function
        /// pointers. See the [module documentation](self).
        #[allow(non_snake_case, missing_docs)]
        #[derive(Clone, Copy)]
        pub struct Sdk {
            $( pub $name: unsafe extern "C" fn($( $arg: $ty ),*) -> spinError, )+
        }

        /// The names of the functions in [`Sdk`], in table order.
        pub const SDK_SYMBOLS: &[&str] = &[$( stringify!($name) ),+];

        /// The table that points into the linked `libSpinnaker_C`.
        #[cfg(feature = "link-spinnaker")]
        static REAL: Sdk = Sdk { $( $name: spinnaker_sys::$name, )+ };

        /// Build an [`Sdk`](crate::system::sdk::Sdk) table from a module (or
        /// any path) that defines one `unsafe extern "C" fn` per table entry,
        /// with the entry's name and signature. A missing or mistyped function
        /// is a compile error. Usable in a `static` initializer.
        #[macro_export]
        macro_rules! sdk_from_module {
            ($d module:path) => {{
                use $d module as sdk_impl;
                $crate::system::sdk::Sdk { $( $name: sdk_impl::$name, )+ }
            }};
        }
    };
}

sdk_functions! { ($)
    // --- system ---
    fn spinSystemGetInstance(phSystem: *mut spinSystem);
    fn spinSystemReleaseInstance(hSystem: spinSystem);
    fn spinSystemGetLibraryVersion(hSystem: spinSystem, hLibraryVersion: *mut spinLibraryVersion);
    fn spinSystemGetTLNodeMap(hSystem: spinSystem, phNodeMap: *mut spinNodeMapHandle);
    fn spinSystemGetInterfaces(hSystem: spinSystem, hInterfaceList: spinInterfaceList);
    fn spinSystemGetCamerasEx(
        hSystem: spinSystem,
        bUpdateInterfaces: bool8_t,
        bUpdateCameras: bool8_t,
        hCameraList: spinCameraList,
    );
    // --- interface list ---
    fn spinInterfaceListCreateEmpty(phInterfaceList: *mut spinInterfaceList);
    fn spinInterfaceListGetSize(hInterfaceList: spinInterfaceList, pSize: *mut usize);
    fn spinInterfaceListGet(
        hInterfaceList: spinInterfaceList,
        index: usize,
        phInterface: *mut spinInterface,
    );
    fn spinInterfaceListClear(hInterfaceList: spinInterfaceList);
    fn spinInterfaceListDestroy(hInterfaceList: spinInterfaceList);
    // --- camera list ---
    fn spinCameraListCreateEmpty(phCameraList: *mut spinCameraList);
    fn spinCameraListGetSize(hCameraList: spinCameraList, pSize: *mut usize);
    fn spinCameraListGet(hCameraList: spinCameraList, index: usize, phCamera: *mut spinCamera);
    fn spinCameraListGetBySerial(
        hCameraList: spinCameraList,
        pSerial: *const c_char,
        phCamera: *mut spinCamera,
    );
    fn spinCameraListClear(hCameraList: spinCameraList);
    fn spinCameraListDestroy(hCameraList: spinCameraList);
    // --- interface ---
    fn spinInterfaceUpdateCameras(hInterface: spinInterface, pbChanged: *mut bool8_t);
    fn spinInterfaceGetCamerasEx(
        hInterface: spinInterface,
        bUpdateCameras: bool8_t,
        hCameraList: spinCameraList,
    );
    fn spinInterfaceIsInUse(hInterface: spinInterface, pbIsInUse: *mut bool8_t);
    fn spinInterfaceRelease(hInterface: spinInterface);
    fn spinInterfaceGetTLNodeMap(hInterface: spinInterface, phNodeMap: *mut spinNodeMapHandle);
    // --- camera ---
    fn spinCameraIsValid(hCamera: spinCamera, pbValid: *mut bool8_t);
    fn spinCameraInit(hCamera: spinCamera);
    fn spinCameraDeInit(hCamera: spinCamera);
    fn spinCameraRelease(hCamera: spinCamera);
    fn spinCameraIsInitialized(hCamera: spinCamera, pbInit: *mut bool8_t);
    fn spinCameraIsStreaming(hCamera: spinCamera, pbIsStreaming: *mut bool8_t);
    fn spinCameraGetNodeMap(hCamera: spinCamera, phNodeMap: *mut spinNodeMapHandle);
    fn spinCameraGetTLDeviceNodeMap(hCamera: spinCamera, phNodeMap: *mut spinNodeMapHandle);
    fn spinCameraGetTLStreamNodeMap(hCamera: spinCamera, phNodeMap: *mut spinNodeMapHandle);
    fn spinCameraBeginAcquisition(hCamera: spinCamera);
    fn spinCameraEndAcquisition(hCamera: spinCamera);
    fn spinCameraGetNextImageEx(hCamera: spinCamera, grabTimeout: u64, phImage: *mut spinImage);
    fn spinCameraDiscoverMaxPacketSize(hCamera: spinCamera, pMaxPacketSize: *mut c_uint);
    // --- image ---
    fn spinImageIsIncomplete(hImage: spinImage, pbIsIncomplete: *mut bool8_t);
    fn spinImageGetStatus(hImage: spinImage, pStatus: *mut spinImageStatus);
    fn spinImageGetStatusDescription(
        status: spinImageStatus,
        pBuf: *mut c_char,
        pBufLen: *mut usize,
    );
    fn spinImageGetTimeStamp(hImage: spinImage, pTimeStamp: *mut u64);
    fn spinImageGetFrameID(hImage: spinImage, pFrameID: *mut u64);
    fn spinImageGetData(hImage: spinImage, ppData: *mut *mut c_void);
    fn spinImageGetWidth(hImage: spinImage, pWidth: *mut usize);
    fn spinImageGetHeight(hImage: spinImage, pHeight: *mut usize);
    fn spinImageGetStride(hImage: spinImage, pStride: *mut usize);
    fn spinImageGetBufferSize(hImage: spinImage, pSize: *mut usize);
    fn spinImageGetPixelFormat(hImage: spinImage, pPixelFormat: *mut spinPixelFormatEnums);
    fn spinImageChunkDataGetIntValue(hImage: spinImage, pName: *const c_char, pValue: *mut i64);
    fn spinImageRelease(hImage: spinImage);
    // --- nodemap and node ---
    fn spinNodeMapGetNumNodes(hNodeMap: spinNodeMapHandle, pValue: *mut usize);
    fn spinNodeMapGetNodeByIndex(
        hNodeMap: spinNodeMapHandle,
        index: usize,
        phNode: *mut spinNodeHandle,
    );
    fn spinNodeMapGetNode(
        hNodeMap: spinNodeMapHandle,
        pName: *const c_char,
        phNode: *mut spinNodeHandle,
    );
    fn spinNodeGetName(hNode: spinNodeHandle, pBuf: *mut c_char, pBufLen: *mut usize);
    fn spinNodeGetType(hNode: spinNodeHandle, pType: *mut spinNodeType);
    fn spinNodeIsAvailable(hNode: spinNodeHandle, pbResult: *mut bool8_t);
    fn spinNodeIsReadable(hNode: spinNodeHandle, pbResult: *mut bool8_t);
    fn spinNodeIsWritable(hNode: spinNodeHandle, pbResult: *mut bool8_t);
    fn spinNodeIsImplemented(hNode: spinNodeHandle, pbResult: *mut bool8_t);
    fn spinNodeGetAccessMode(hNode: spinNodeHandle, pAccessMode: *mut spinAccessMode);
    fn spinNodeToString(hNode: spinNodeHandle, pBuf: *mut c_char, pBufLen: *mut usize);
    fn spinNodeFromString(hNode: spinNodeHandle, pBuf: *const c_char);
    fn spinIntegerGetValue(hNode: spinNodeHandle, pValue: *mut i64);
    fn spinIntegerSetValueEx(hNode: spinNodeHandle, bVerify: bool8_t, value: i64);
    fn spinIntegerGetMax(hNode: spinNodeHandle, pValue: *mut i64);
    fn spinFloatGetValue(hNode: spinNodeHandle, pValue: *mut f64);
    fn spinFloatSetValueEx(hNode: spinNodeHandle, bVerify: bool8_t, value: f64);
    fn spinBooleanGetValue(hNode: spinNodeHandle, pbValue: *mut bool8_t);
    fn spinBooleanSetValue(hNode: spinNodeHandle, value: bool8_t);
    fn spinStringGetValue(hNode: spinNodeHandle, pBuf: *mut c_char, pBufLen: *mut usize);
    fn spinStringSetValueEx(hNode: spinNodeHandle, bVerify: bool8_t, pBuf: *const c_char);
    fn spinEnumerationGetEntryByName(
        hEnumNode: spinNodeHandle,
        pName: *const c_char,
        phEntry: *mut spinNodeHandle,
    );
    fn spinEnumerationEntryGetIntValue(hNode: spinNodeHandle, pValue: *mut i64);
    fn spinEnumerationSetIntValue(hEnumNode: spinNodeHandle, value: i64);
    fn spinEnumerationGetCurrentEntry(hEnumNode: spinNodeHandle, phEntry: *mut spinNodeHandle);
    fn spinEnumerationEntryGetSymbolic(
        hNode: spinNodeHandle,
        pBuf: *mut c_char,
        pBufLen: *mut usize,
    );
    fn spinCommandExecute(hNode: spinNodeHandle);
    // --- last error (process-global; see `err_lock`) ---
    fn spinErrorGetLast(pError: *mut spinError);
    fn spinErrorGetLastMessage(pBuf: *mut c_char, pBufLen: *mut usize);
    fn spinErrorGetLastFullMessage(pBuf: *mut c_char, pBufLen: *mut usize);
}

impl Sdk {
    /// The table that calls the linked `libSpinnaker_C` (4.2.0.46).
    #[cfg(feature = "link-spinnaker")]
    #[must_use]
    pub fn real() -> &'static Self {
        &REAL
    }

    /// `true` if `self` is the table that points into the linked SDK.
    #[must_use]
    pub fn is_real(&self) -> bool {
        #[cfg(feature = "link-spinnaker")]
        {
            std::ptr::eq(self, &REAL)
        }
        #[cfg(not(feature = "link-spinnaker"))]
        {
            false
        }
    }
}

impl std::fmt::Debug for Sdk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sdk")
            .field("real", &self.is_real())
            .field("functions", &SDK_SYMBOLS.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every Appendix E symbol is callable through the table, and the three
    /// additions are the only extras.
    #[test]
    fn table_is_appendix_e_plus_three() {
        for symbol in spinnaker_sys::APPENDIX_E_SYMBOLS {
            assert!(
                SDK_SYMBOLS.contains(symbol),
                "{symbol} is missing from the Sdk table"
            );
        }
        let extras: Vec<&str> = SDK_SYMBOLS
            .iter()
            .copied()
            .filter(|s| !spinnaker_sys::APPENDIX_E_SYMBOLS.contains(s))
            .collect();
        assert_eq!(
            extras,
            [
                "spinSystemGetTLNodeMap",
                "spinCameraDiscoverMaxPacketSize",
                "spinStringSetValueEx"
            ]
        );
    }

    /// The table cannot make an implicit-flag discovery, wait on a command,
    /// or register an event handler: the functions are not in it.
    #[test]
    fn forbidden_functions_are_not_in_the_table() {
        for forbidden in [
            "spinSystemGetCameras",
            "spinInterfaceGetCameras",
            "spinSystemUpdateCameras",
            "spinSystemUpdateCamerasEx",
            "spinCommandIsDone",
            "spinCameraForceIP",
            "spinCameraWritePort",
        ] {
            assert!(!SDK_SYMBOLS.contains(&forbidden), "{forbidden}");
        }
        assert!(!SDK_SYMBOLS
            .iter()
            .any(|s| s.contains("Register") || s.contains("EventHandler")));
    }

    #[test]
    fn no_duplicate_entries() {
        let mut names = SDK_SYMBOLS.to_vec();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), SDK_SYMBOLS.len());
    }
}
