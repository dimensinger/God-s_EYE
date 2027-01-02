import {zh} from '../core/stored-text.js'
export function cameraReason(e){
  return {NotAllowedError:zh('cam.denied'),
    NotFoundError:zh('cam.notFound'),
    NotReadableError:zh('cam.busy'),
    OverconstrainedError:zh('cam.unsupportedSpec'),
    NotSupportedError:zh('cam.unsupportedRecording')}[e.name]||e.message||String(e)
}
